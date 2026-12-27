// Exact-zero activation-sparse MoE down projection on CUDA (moe-sparse-down.cu): layout packing
// (row-major <-> channel-major, indexed fills, in-place flip), the slot copy of the expert cache
// kernels into a managed bank (moe-sparse-down-copy.cuh) and the sparse kernel, checked bit for bit
// against a host model of the layouts and of the dense FMA sequence.
//
// Build (standalone, no ggml library needed):
//   nvcc -std=c++17 -O3 -arch=sm_86 -ccbin g++-13 --ptxas-options=-v -Iggml/include -Iggml/src -Iggml/src/ggml-cuda \
//        tests/test-moe-sparse-down-cuda.cu ggml/src/ggml-cuda/moe-sparse-down.cu -o /tmp/test-moe-sparse-down-cuda
// Usage:
//   test-moe-sparse-down-cuda          -> correctness
//   test-moe-sparse-down-cuda --bench  -> correctness + dense vs sparse timings

#include "moe-sparse-down.cuh"
#include "moe-sparse-down-copy.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

static int g_fail = 0;

#define EXPECT(c, ...) do { if (!(c)) { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } } while (0)
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

static uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

static bool same_bits(float a, float b) {
    return (std::isnan(a) && std::isnan(b)) || f2u(a) == f2u(b);
}

static uint16_t bf16_rne(float f) {
    const uint32_t u = f2u(f);
    if (std::isnan(f)) { return 0x7fc0; }
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static float bf16_to_f32(uint16_t b) { return u2f((uint32_t) b << 16); }

template <typename T>
struct dbuf {
    T * p = nullptr;
    size_t n = 0;
    explicit dbuf(size_t n_) : n(n_) { CK(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T))); }
    ~dbuf() { cudaFree(p); }
    void up(const std::vector<T> & v) { CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> down() const { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};

// ------------------------------------------------------------------------------------- host model

static int blk_bytes(int fmt) { return fmt == GGML_CUDA_MSD_Q4_0 ? 18 : 17; }
static int scale_bytes(int fmt) { return fmt == GGML_CUDA_MSD_Q4_0 ? 2 : 1; }

static const float k_mxfp4[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

static float host_scale(int fmt, const uint8_t * blk) {
    if (fmt == GGML_CUDA_MSD_Q4_0) {
        uint16_t d;
        std::memcpy(&d, blk, 2);
        __half_raw hr;
        hr.x = d;
        return __half2float(__half(hr));
    }
    const uint32_t e = blk[0];
    return u2f(e < 2 ? (0x00200000u << e) : ((e - 1u) << 23));
}

static float host_w(int fmt, uint32_t nib) {
    return fmt == GGML_CUDA_MSD_Q4_0 ? (float) ((int) nib - 8) : k_mxfp4[nib];
}

// row-major slot -> channel-major slot
static void host_to_cm(int fmt, const uint8_t * src, uint8_t * dst, int64_t M, int64_t K) {
    const int BLK = blk_bytes(fmt), SB = scale_bytes(fmt);
    const int64_t G = K / 32;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t g = 0; g < G; ++g) {
            const uint8_t * b = src + (size_t) r * G * BLK + (size_t) g * BLK;
            uint8_t * gb = dst + (size_t) g * BLK * M;
            for (int i = 0; i < SB; ++i) { gb[(size_t) r * SB + i] = b[i]; }
            for (int p = 0; p < 16; ++p) { gb[(size_t) SB * M + (size_t) p * M + r] = b[SB + p]; }
        }
    }
}

// The kernel's dense sequence for one route: 8 block slices, fma chains, ordered slice sum, + 0.
static void host_route(int fmt, const uint8_t * slot_rows, int64_t M, int64_t K, const float * h, float * out) {
    const int BLK = blk_bytes(fmt), SB = scale_bytes(fmt);
    const int G = (int) (K / 32);
    const int gps = (G + 7) / 8;
    for (int64_t r = 0; r < M; ++r) {
        float sum = 0.0f;
        for (int w = 0; w < 8; ++w) {
            float part = 0.0f;
            const int g_lo = std::min(G, w * gps), g_hi = std::min(G, g_lo + gps);
            for (int g = g_lo; g < g_hi; ++g) {
                const uint8_t * b = slot_rows + (size_t) r * G * BLK + (size_t) g * BLK;
                float s = 0.0f;
                for (int p = 0; p < 16; ++p) {
                    s = std::fmaf(host_w(fmt, b[SB + p] & 15u), h[32 * g + p], s);
                    s = std::fmaf(host_w(fmt, b[SB + p] >> 4), h[32 * g + p + 16], s);
                }
                part = std::fmaf(host_scale(fmt, b), s, part);
            }
            sum = w == 0 ? part : std::fmaf(part, 1.0f, sum);
        }
        out[r] = sum + 0.0f;
    }
}

template <typename F>
static void parallel_for(int n, F f) {
    const int nt = std::max(1, std::min(n, (int) std::thread::hardware_concurrency() / 2));
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i) {
        th.emplace_back([&, i] { for (int j = i; j < n; j += nt) { f(j); } });
    }
    for (auto & t : th) { t.join(); }
}

static std::vector<uint8_t> make_bank(int fmt, int n_slots, int64_t M, int64_t K, std::mt19937 & rng, bool extremes) {
    const int BLK = blk_bytes(fmt);
    const size_t nb = (size_t) M * (K / 32) * BLK;
    std::vector<uint8_t> v(nb * n_slots);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> ex(118, 130);
    std::uniform_real_distribution<float> dq(0.001f, 0.1f);
    for (size_t i = 0; i < v.size(); i += BLK) {
        for (int j = 0; j < BLK; ++j) { v[i + j] = (uint8_t) byte(rng); }
        if (fmt == GGML_CUDA_MSD_MXFP4) {
            v[i] = (uint8_t) ex(rng);
            if (extremes) {
                const int pick = byte(rng) & 7;
                v[i] = pick == 0 ? 0 : pick == 1 ? 255 : pick == 2 ? 1 : pick == 3 ? 254 : v[i];
            }
        } else {
            const __half d = __float2half(dq(rng) * ((byte(rng) & 1) ? 1.0f : -1.0f));
            const __half_raw hr = d;
            std::memcpy(&v[i], &hr.x, 2);
        }
    }
    return v;
}

static void fill_h(float * h, int64_t K, double sparsity, std::mt19937 & rng, bool specials) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t i = 0; i < K; ++i) {
        h[i] = u(rng) < sparsity ? ((rng() & 1) ? -0.0f : 0.0f) : nd(rng);
    }
    if (specials && K >= 128) {
        h[3]  = NAN;
        h[40] = -0.0f;
        h[41] = 1e-40f;       // subnormal
        h[77] = u2f(0x80000001u);
    }
}

// --------------------------------------------------------------------------------------- packing

static void test_pack() {
    std::mt19937 rng(11);
    for (int fmt : { GGML_CUDA_MSD_MXFP4, GGML_CUDA_MSD_Q4_0 }) {
        for (int64_t M : { 768, 769, 40, 130 }) {
            for (int64_t K : { 2048, 64, 96 }) {
                const int n = 3;
                const size_t nb = ggml_cuda_msd_slot_bytes(fmt, M, K);
                const auto rows = make_bank(fmt, n, M, K, rng, false);
                std::vector<uint8_t> cm(rows.size());
                for (int s = 0; s < n; ++s) { host_to_cm(fmt, rows.data() + s * nb, cm.data() + s * nb, M, K); }

                dbuf<uint8_t> d_rows(rows.size()), d_cm(rows.size()), d_back(rows.size()), d_scr(nb);
                d_rows.up(rows);
                ggml_cuda_msd_pack(fmt, d_rows.p, nb, d_cm.p, nb, M, K, n, nullptr, false, 0);
                ggml_cuda_msd_pack(fmt, d_cm.p, nb, d_back.p, nb, M, K, n, nullptr, true, 0);
                CK(cudaDeviceSynchronize());
                EXPECT(d_cm.down() == cm, "pack fmt=%d M=%lld K=%lld", fmt, (long long) M, (long long) K);
                EXPECT(d_back.down() == rows, "unpack fmt=%d M=%lld K=%lld", fmt, (long long) M, (long long) K);

                // in-place flip both ways
                dbuf<uint8_t> d_bank(rows.size());
                d_bank.up(rows);
                ggml_cuda_msd_flip(fmt, d_bank.p, nb, M, K, n, d_scr.p, false, 0);
                CK(cudaDeviceSynchronize());
                EXPECT(d_bank.down() == cm, "flip to channel-major fmt=%d M=%lld K=%lld", fmt, (long long) M, (long long) K);
                ggml_cuda_msd_flip(fmt, d_bank.p, nb, M, K, n, d_scr.p, true, 0);
                CK(cudaDeviceSynchronize());
                EXPECT(d_bank.down() == rows, "flip back fmt=%d M=%lld K=%lld", fmt, (long long) M, (long long) K);

                // indexed fills from a 3-slot staging area into a 6-slot bank (larger slot stride)
                const size_t stride = nb + 64;
                const int n_bank = 6;
                std::vector<uint8_t> bank0(stride * n_bank, 0xA5);
                dbuf<uint8_t> d_bank6(bank0.size());
                d_bank6.up(bank0);
                const std::vector<int2> fills = { { 0, 5 }, { 2, 1 }, { 1, 3 } };
                dbuf<int2> d_fills(fills.size());
                d_fills.up(fills);
                ggml_cuda_msd_pack(fmt, d_rows.p, nb, d_bank6.p, stride, M, K, (int) fills.size(), d_fills.p, false, 0);
                CK(cudaDeviceSynchronize());
                std::vector<uint8_t> want = bank0;
                for (const auto & f : fills) {
                    std::memcpy(want.data() + f.y * stride, cm.data() + f.x * nb, nb);
                }
                EXPECT(d_bank6.down() == want, "fills fmt=%d M=%lld K=%lld", fmt, (long long) M, (long long) K);
            }
        }
    }
}

// ---------------------------------------------------------------------- slot copy into a managed bank

struct copy_desc {
    const uint8_t * src;
    uint8_t *       dst;
    size_t          bytes;
};

// the copy loop of the expert cache kernels: converted copy into a channel-major bank, else a plain copy
__global__ void k_test_cm_copy(const ggml_cuda_msd_cm_table * tab, const copy_desc * descs, int n_desc) {
    for (int c = 0; c < n_desc; ++c) {
        const copy_desc d = descs[c];
        if (ggml_cuda_msd_cm_copy(tab, d.src, d.dst, d.bytes, blockIdx.x, gridDim.x)) {
            continue;
        }
        for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < d.bytes; i += (size_t) gridDim.x * blockDim.x) {
            d.dst[i] = d.src[i];
        }
    }
}

static void test_cm_copy() {
    std::mt19937 rng(23);
    for (int fmt : { GGML_CUDA_MSD_MXFP4, GGML_CUDA_MSD_Q4_0 }) {
        for (int64_t M : { 768, 769, 40, 130 }) {
            for (int64_t K : { 2048, 64, 96, 1856 }) {
                const int    n_src  = 3;
                const int    n_bank = 6;
                const size_t nb     = ggml_cuda_msd_slot_bytes(fmt, M, K);
                const auto   rows   = make_bank(fmt, n_src, M, K, rng, false);
                std::vector<uint8_t> cm(rows.size());
                for (int s = 0; s < n_src; ++s) { host_to_cm(fmt, rows.data() + s * nb, cm.data() + s * nb, M, K); }

                // host-mapped source, one byte off alignment so the row spans need the edge loads
                uint8_t * h_src = nullptr;
                CK(cudaHostAlloc((void **) &h_src, rows.size() + 16, cudaHostAllocMapped));
                std::memcpy(h_src + 1, rows.data(), rows.size());
                uint8_t * d_src = nullptr;
                CK(cudaHostGetDevicePointer((void **) &d_src, h_src, 0));

                const std::vector<uint8_t> bank0(nb * n_bank, 0xA5);
                dbuf<uint8_t> d_bank(bank0.size()), d_other(nb);
                dbuf<int> d_flag(1);
                dbuf<ggml_cuda_msd_cm_table> d_tab(1);
                ggml_cuda_msd_cm_table tab = {};
                tab.n = 2;
                tab.e[0] = { 1, 4096, 4096, d_flag.p, GGML_CUDA_MSD_MXFP4, 1, 1, 0 }; // an unrelated bank first
                tab.e[1] = { (uintptr_t) d_bank.p, (uintptr_t) d_bank.p + bank0.size(), nb, d_flag.p, fmt, (int) M, (int) (K / 32), 0 };
                d_tab.up({ tab });

                // one slot, a run of two slots, and a destination outside every bank
                const std::vector<copy_desc> descs = {
                    { d_src + 1 + 0 * nb, d_bank.p + 5 * nb, nb },
                    { d_src + 1 + 1 * nb, d_bank.p + 1 * nb, 2 * nb },
                    { d_src + 1 + 2 * nb, d_other.p,         nb },
                };
                dbuf<copy_desc> d_descs(descs.size());
                d_descs.up(descs);

                for (int layout : { GGML_CUDA_MSD_LAYOUT_CM, 0 }) {
                    for (int n_blocks : { 1, 7, 64 }) {
                        d_flag.up({ layout });
                        d_bank.up(bank0);
                        k_test_cm_copy<<<n_blocks, 128>>>(d_tab.p, d_descs.p, (int) descs.size());
                        CK(cudaGetLastError());
                        CK(cudaDeviceSynchronize());
                        const std::vector<uint8_t> & img = layout == GGML_CUDA_MSD_LAYOUT_CM ? cm : rows;
                        std::vector<uint8_t> want = bank0;
                        std::memcpy(want.data() + 5 * nb, img.data(), nb);
                        std::memcpy(want.data() + 1 * nb, img.data() + nb, 2 * nb);
                        EXPECT(d_bank.down() == want, "slot copy fmt=%d M=%lld K=%lld layout=%d blocks=%d", fmt, (long long) M, (long long) K, layout, n_blocks);
                        EXPECT(d_other.down() == std::vector<uint8_t>(rows.begin() + 2 * nb, rows.end()),
                                "plain copy outside the banks fmt=%d M=%lld K=%lld layout=%d blocks=%d", fmt, (long long) M, (long long) K, layout, n_blocks);
                    }
                }
                CK(cudaFreeHost(h_src));
            }
        }
    }
    // no table: every copy is plain
    {
        const std::vector<uint8_t> src = { 1, 2, 3, 4, 5, 6, 7 };
        dbuf<uint8_t> d_s(src.size()), d_d(src.size());
        d_s.up(src);
        const std::vector<copy_desc> descs = { { d_s.p, d_d.p, src.size() } };
        dbuf<copy_desc> d_descs(1);
        d_descs.up(descs);
        k_test_cm_copy<<<3, 128>>>(nullptr, d_descs.p, 1);
        CK(cudaDeviceSynchronize());
        EXPECT(d_d.down() == src, "plain copy without a table");
    }
}

// ---------------------------------------------------------------------------------- sparse kernel

struct case_cfg {
    int     fmt;
    int     N;
    int64_t M;
    int64_t K;
    int     n_used;
    double  sparsity;
    bool    bf16;
    bool    specials;
    bool    extremes;
};

static int g_cases = 0;

static void run_case(const case_cfg & c, std::mt19937 & rng) {
    const int n_slots = 24;
    const size_t nb = ggml_cuda_msd_slot_bytes(c.fmt, c.M, c.K);
    const auto rows = make_bank(c.fmt, n_slots, c.M, c.K, rng, c.extremes);
    std::vector<uint8_t> cm(rows.size());
    for (int s = 0; s < n_slots; ++s) { host_to_cm(c.fmt, rows.data() + s * nb, cm.data() + s * nb, c.M, c.K); }

    // routing: duplicates within a token and across tokens, -1 and out of range slots
    const int n_routes = c.N * c.n_used;
    std::vector<int32_t> ids((size_t) n_routes);
    std::uniform_int_distribution<int> slot(0, n_slots - 1);
    for (int t = 0; t < c.N; ++t) {
        for (int k = 0; k < c.n_used; ++k) {
            int v = slot(rng);
            if (k == 1) { v = (t % 3 == 0) ? 7 : v; }               // shared across tokens
            if (k == 2 && c.n_used > 3) { v = ids[(size_t) t * c.n_used]; } // duplicate inside a token
            if (k == c.n_used - 1 && t % 4 == 1) { v = -1; }
            if (k == c.n_used - 2 && t % 5 == 2) { v = n_slots + 3; }
            ids[(size_t) t * c.n_used + k] = v;
        }
    }
    std::vector<float> h((size_t) n_routes * c.K);
    for (int r = 0; r < n_routes; ++r) {
        fill_h(h.data() + (size_t) r * c.K, c.K, c.sparsity, rng, c.specials && r % 3 == 0);
    }
    std::vector<uint16_t> h16;
    if (c.bf16) {
        h16.resize(h.size());
        for (size_t i = 0; i < h.size(); ++i) { h16[i] = bf16_rne(h[i]); h[i] = bf16_to_f32(h16[i]); }
    }

    std::vector<float> ref((size_t) n_routes * c.M);
    parallel_for(n_routes, [&](int r) {
        const int id = ids[(size_t) r];
        float * o = ref.data() + (size_t) r * c.M;
        if (id < 0 || id >= n_slots) {
            std::fill(o, o + c.M, 0.0f);
            return;
        }
        host_route(c.fmt, rows.data() + (size_t) id * nb, c.M, c.K, h.data() + (size_t) r * c.K, o);
    });

    dbuf<uint8_t> d_cm(cm.size()), d_rows(rows.size());
    d_cm.up(cm);
    d_rows.up(rows);
    dbuf<int32_t> d_ids(ids.size());
    d_ids.up(ids);
    dbuf<float> d_h(h.size());
    dbuf<uint16_t> d_h16(c.bf16 ? h16.size() : 1);
    if (c.bf16) { d_h16.up(h16); } else { d_h.up(h); }
    dbuf<int> d_flag(1);
    const size_t es = c.bf16 ? 2 : 4;
    dbuf<uint8_t> d_out((size_t) n_routes * c.M * es);

    ggml_cuda_msd_args a;
    a.fmt = c.fmt;
    a.bf16 = c.bf16;
    a.slot_stride = nb;
    a.n_slots = n_slots;
    a.M = c.M;
    a.K = c.K;
    a.h = c.bf16 ? (const void *) d_h16.p : (const void *) d_h.p;
    a.h_s1 = c.K;
    a.h_s2 = c.K * c.n_used;
    a.ids = d_ids.p;
    a.ids_s1 = c.n_used;
    a.n_used = c.n_used;
    a.n_tokens = c.N;
    a.dst = d_out.p;
    a.d_s1 = c.M;
    a.d_s2 = c.M * c.n_used;

    // channel-major sparse, channel-major dense, row-major bank through the layout flag
    for (int mode = 0; mode < 3; ++mode) {
        a.dense = mode == 1;
        a.bank = mode == 2 ? (const void *) d_rows.p : (const void *) d_cm.p;
        const int flag = mode == 2 ? 0 : GGML_CUDA_MSD_LAYOUT_CM;
        CK(cudaMemcpy(d_flag.p, &flag, sizeof(int), cudaMemcpyHostToDevice));
        a.layout = d_flag.p;
        CK(cudaMemset(d_out.p, 0xCD, d_out.n));
        EXPECT(ggml_cuda_msd_launch(a, 0), "launch rejected");
        CK(cudaDeviceSynchronize());
        const auto out = d_out.down();
        int bad = 0;
        size_t first = 0;
        float fr = 0, fg = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            float got, want = ref[i];
            if (c.bf16) {
                uint16_t b;
                std::memcpy(&b, out.data() + 2 * i, 2);
                got  = bf16_to_f32(b);
                want = bf16_to_f32(bf16_rne(want));
            } else {
                std::memcpy(&got, out.data() + 4 * i, 4);
            }
            if (!same_bits(want, got)) {
                if (bad++ == 0) { first = i; fr = want; fg = got; }
            }
        }
        EXPECT(bad == 0, "fmt=%d N=%d M=%lld K=%lld sp=%.2f bf16=%d specials=%d extremes=%d mode=%d: %d mismatches, first route %zu row %zu: want %a got %a",
               c.fmt, c.N, (long long) c.M, (long long) c.K, c.sparsity, (int) c.bf16, (int) c.specials, (int) c.extremes, mode, bad,
               first / c.M, first % c.M, fr, fg);
        ++g_cases;
    }
}

static void test_sparse() {
    std::mt19937 rng(5);
    for (int N : { 1, 2, 3, 4, 8, 16 }) {
        for (int64_t M : { 768, 769, 2048 }) {
            for (int64_t K : { 2048, 4096 }) {
                for (double sp : { 0.0, 0.5, 0.85, 1.0 }) {
                    if (M == 2048 && N > 4 && sp != 0.85) { continue; } // keep the host reference time bounded
                    const bool sp_case = sp == 0.5 && K == 2048;
                    run_case({ GGML_CUDA_MSD_MXFP4, N, M, K, 10, sp, false, sp_case, sp_case && M == 769 }, rng);
                }
            }
        }
    }
    for (int N : { 1, 2, 4, 8, 16 }) {
        for (double sp : { 0.0, 0.5, 0.85, 1.0 }) {
            run_case({ GGML_CUDA_MSD_MXFP4, N, 768, 2048, 10, sp, true, sp == 0.5, false }, rng);
        }
    }
    for (int N : { 1, 2, 4, 8, 16 }) {
        for (int64_t M : { 768, 769, 770 }) {
            for (double sp : { 0.0, 0.5, 0.85, 1.0 }) {
                run_case({ GGML_CUDA_MSD_Q4_0, N, M, 2048, 10, sp, false, sp == 0.5, false }, rng);
            }
        }
    }
    run_case({ GGML_CUDA_MSD_Q4_0, 4, 768, 2048, 10, 0.85, true, true, false }, rng);
    // all routes of a chunk on one slot (passes of 4) and n_used = 1
    run_case({ GGML_CUDA_MSD_MXFP4, 16, 768, 2048, 1, 0.85, false, false, false }, rng);
    std::printf("  sparse kernel cases: %d (bit-exact vs host dense sequence)\n", g_cases);
}

// ------------------------------------------------------------------------------------------ bench

static void bench() {
    struct shape { int64_t K, M; int n_used; };
    const shape shapes[] = { { 4096, 768, 10 }, { 4096, 2688, 8 } };
    std::mt19937 rng(99);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    int dev = 0;
    cudaDeviceProp prop;
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("\nbench: %s, MXFP4, warmup 20 + 200 iterations, bank of 128 experts (exceeds L2)\n", prop.name);
    for (const auto & sh : shapes) {
        const int n_slots = 128;
        const size_t nb = ggml_cuda_msd_slot_bytes(GGML_CUDA_MSD_MXFP4, sh.M, sh.K);
        const auto rows = make_bank(GGML_CUDA_MSD_MXFP4, n_slots, sh.M, sh.K, rng, false);
        dbuf<uint8_t> d_rows(rows.size()), d_cm(rows.size());
        d_rows.up(rows);
        ggml_cuda_msd_pack(GGML_CUDA_MSD_MXFP4, d_rows.p, nb, d_cm.p, nb, sh.M, sh.K, n_slots, nullptr, false, 0);
        dbuf<int> d_flag(1);
        for (int N : { 1, 2, 4, 8 }) {
            const int n_routes = N * sh.n_used;
            std::vector<int32_t> ids((size_t) n_routes);
            for (int t = 0; t < N; ++t) {
                std::vector<int> perm(n_slots);
                for (int i = 0; i < n_slots; ++i) { perm[i] = i; }
                std::shuffle(perm.begin(), perm.end(), rng);
                for (int k = 0; k < sh.n_used; ++k) { ids[(size_t) t * sh.n_used + k] = perm[k]; }
            }
            int distinct = 0;
            {
                std::vector<int> s(ids.begin(), ids.end());
                std::sort(s.begin(), s.end());
                distinct = (int) (std::unique(s.begin(), s.end()) - s.begin());
            }
            dbuf<int32_t> d_ids(ids.size());
            d_ids.up(ids);
            dbuf<float> d_h((size_t) n_routes * sh.K), d_out((size_t) n_routes * sh.M);
            for (double sp : { 0.0, 0.5, 0.85, 0.9, 1.0 }) {
                std::vector<float> h((size_t) n_routes * sh.K);
                for (int r = 0; r < n_routes; ++r) { fill_h(h.data() + (size_t) r * sh.K, sh.K, sp, rng, false); }
                d_h.up(h);
                ggml_cuda_msd_args a;
                a.fmt = GGML_CUDA_MSD_MXFP4;
                a.slot_stride = nb;
                a.n_slots = n_slots;
                a.M = sh.M;
                a.K = sh.K;
                a.h = d_h.p;
                a.h_s1 = sh.K;
                a.h_s2 = sh.K * sh.n_used;
                a.ids = d_ids.p;
                a.ids_s1 = sh.n_used;
                a.n_used = sh.n_used;
                a.n_tokens = N;
                a.dst = d_out.p;
                a.d_s1 = sh.M;
                a.d_s2 = sh.M * sh.n_used;
                double us[3];
                for (int mode = 0; mode < 3; ++mode) { // 0 dense CM, 1 sparse CM, 2 sparse on row-major
                    a.dense = mode == 0;
                    a.bank = mode == 2 ? (const void *) d_rows.p : (const void *) d_cm.p;
                    const int flag = mode == 2 ? 0 : GGML_CUDA_MSD_LAYOUT_CM;
                    CK(cudaMemcpy(d_flag.p, &flag, sizeof(int), cudaMemcpyHostToDevice));
                    a.layout = d_flag.p;
                    for (int i = 0; i < 20; ++i) { ggml_cuda_msd_launch(a, 0); }
                    CK(cudaEventRecord(e0));
                    for (int i = 0; i < 200; ++i) { ggml_cuda_msd_launch(a, 0); }
                    CK(cudaEventRecord(e1));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    us[mode] = ms * 1e3 / 200.0;
                }
                const double gbs = (double) distinct * nb / (us[0] * 1e3);
                std::printf("  K=%lld M=%lld n_used=%d N=%d sparsity=%3.0f%%: dense %7.1f us (%5.0f GB/s)  sparse %7.1f us (%.2fx)  sparse/row-major %7.1f us\n",
                            (long long) sh.K, (long long) sh.M, sh.n_used, N, sp * 100, us[0], gbs, us[1], us[0] / us[1], us[2]);
            }
        }
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

int main(int argc, char ** argv) {
    const bool do_bench = argc > 1 && std::string(argv[1]) == "--bench";
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("test-moe-sparse-down-cuda: no CUDA device, skipped\n");
        return 77;
    }
    auto section = [](const char * name, void (*fn)()) {
        const int before = g_fail;
        fn();
        std::printf("  %-50s %s\n", name, g_fail == before ? "ok" : "FAIL");
    };
    section("pack / unpack / fills / in-place flip", test_pack);
    section("cache slot copy into a managed bank", test_cm_copy);
    section("sparse kernel MXFP4 + Q4_0, FP32 + BF16", test_sparse);
    if (do_bench) {
        bench();
    }
    std::printf("%s (%d failures)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail);
    return g_fail ? 1 : 0;
}
