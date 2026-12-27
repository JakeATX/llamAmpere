// Wide verify (ggml/src/ggml-cuda/wide64-verify.cu) parity, CUDA graph cache and microbench for GGML_TYPE_AIT5V_U2_512.
//
// Build from the repository root (one command, no ggml libraries needed):
//   nvcc -std=c++17 -O3 -arch=sm_86 -Iggml/include tests/test-wide64-verify.cu -o test-wide64-verify
// Optional: also compare against the in-tree kernels of ait5v.cu (bit-exact vs the N <= 16 verify kernel on 8-column
// chunks, tolerance vs the N > 16 prefill kernel and its timing) by linking a CUDA build of ggml:
//   nvcc -std=c++17 -O3 -arch=sm_86 -Iggml/include -DWIDE64_TEST_GGML_REF tests/test-wide64-verify.cu -o test-wide64-verify -Lbuild/bin -lggml-cuda -lggml-base -Xlinker -rpath=build/bin
// Run (needs an NVIDIA GPU with SM >= 8.0; pin it with CUDA_VISIBLE_DEVICES):
//   ./test-wide64-verify [--quick] [--iters N] [--no-bench] [--no-graph]
//
// Checks, for N in {1, 8, 16, 17, 24, 25, 32, 33, 40, 48, 49, 56, 64} on the Muse Glimmer 30B shapes, modes 0 and 1:
//   - every output column is bit-identical to the 8-column verify kernel run on that column's chunk (per column the
//     wide kernels use the same integer sums, epilogue and sum order);
//   - sampled slabs match a host reference built from the format's own CPU decoder (ggml-ait5v.h), exact integer dots
//     and a double epilogue, within 1e-5 of the absolute-sum scale of each output;
//   - the graph cache: capture + replay at N = 1, 8, 16, 32, 64 is bit-identical to eager launches, 5 captures, 5 hits,
//     0 fallbacks.
// Synthetic data: random coarse/fine words (every bit pattern is a valid block), fp16 row scales in +-[0.004, 0.012],
// int8 activations with per-H256 scales and Xs = sum(q) * d as ggml_cuda_ait5v_prep_q8 writes them.

#define GGML_WIDE64_STANDALONE
#include "../ggml/src/ggml-cuda/wide64-verify.cu"

#include <cuda_fp16.h>

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#if defined(WIDE64_TEST_GGML_REF)
void ggml_cuda_ait5v_mul_mat_raw(const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy, int mode, cudaStream_t stream);
#endif

#define CK(x) WIDE64_CUDA_CHECK(x)

static int g_fail = 0;

struct rng64 {
    uint64_t s;
    explicit rng64(uint64_t seed) : s(seed * 0x9e3779b97f4a7c15ull + 1) {}
    uint64_t next() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 0x2545f4914f6cdd1dull;
    }
    double uni() { return (double) (next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct shape_t {
    const char * name;
    int64_t M, K;
};

struct problem {
    shape_t sh;
    int64_t ldy, n_h256;
    std::vector<uint8_t> w;
    std::vector<int8_t>  xq;
    std::vector<float>   xd, xs;
    uint8_t * d_w = nullptr;
    int8_t  * d_xq = nullptr;
    float   * d_xd = nullptr, * d_xs = nullptr, * d_y = nullptr, * d_y2 = nullptr;
    // host reference for the sampled slabs: [slab][row][col]
    std::vector<int64_t> slabs;
    std::vector<double>  ref, scale;
};

static constexpr int NMAX = 64;

static void make_problem(problem & p, const shape_t & sh, uint64_t seed) {
    p.sh     = sh;
    p.ldy    = sh.M + 16; // a padded stride catches column-offset mistakes
    p.n_h256 = sh.K / 256;
    const int64_t n_slabs = sh.M / 16, n_blk = sh.K / 512;
    rng64 r(seed);

    p.w.resize((size_t) (n_slabs * n_blk * AIT5V_BLOCK_BYTES));
    for (size_t i = 0; i + 8 <= p.w.size(); i += 8) {
        const uint64_t v = r.next();
        std::memcpy(&p.w[i], &v, 8);
    }
    for (int64_t b = 0; b < n_slabs * n_blk; ++b) {
        uint8_t * blk = &p.w[(size_t) b * AIT5V_BLOCK_BYTES];
        for (int row = 0; row < 16; ++row) {
            const float d = (float) ((0.004 + 0.008 * r.uni()) * (r.uni() < 0.1 ? -1.0 : 1.0));
            const __half h = __float2half(d);
            std::memcpy(blk + 2 * row, &h, 2);
        }
    }

    p.xq.resize((size_t) (NMAX * sh.K));
    p.xd.resize((size_t) (NMAX * p.n_h256));
    p.xs.resize(p.xd.size());
    for (int64_t n = 0; n < NMAX; ++n) {
        for (int64_t h = 0; h < p.n_h256; ++h) {
            int sum = 0;
            for (int k = 0; k < 256; ++k) {
                double g = 0.0;
                for (int j = 0; j < 4; ++j) {
                    g += r.uni() - 0.5;
                }
                const int q = std::max(-127, std::min(127, (int) std::lround(g * 110.0)));
                p.xq[(size_t) (n * sh.K + h * 256 + k)] = (int8_t) q;
                sum += q;
            }
            const float dx = (float) (0.002 + 0.018 * r.uni());
            p.xd[(size_t) (n * p.n_h256 + h)] = dx;
            p.xs[(size_t) (n * p.n_h256 + h)] = (float) sum * dx;
        }
    }

    CK(cudaMalloc(&p.d_w, p.w.size()));
    CK(cudaMalloc(&p.d_xq, p.xq.size()));
    CK(cudaMalloc(&p.d_xd, p.xd.size() * sizeof(float)));
    CK(cudaMalloc(&p.d_xs, p.xs.size() * sizeof(float)));
    CK(cudaMalloc(&p.d_y,  (size_t) (NMAX * p.ldy) * sizeof(float)));
    CK(cudaMalloc(&p.d_y2, (size_t) (NMAX * p.ldy) * sizeof(float)));
    CK(cudaMemcpy(p.d_w, p.w.data(), p.w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(p.d_xq, p.xq.data(), p.xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(p.d_xd, p.xd.data(), p.xd.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(p.d_xs, p.xs.data(), p.xs.size() * sizeof(float), cudaMemcpyHostToDevice));

    // host reference from the CPU decoder of the format: q = 3 * coarse + 8 * fine, w = d * (q - 118)
    p.slabs = { 0, n_slabs / 2, n_slabs - 1 };
    const size_t n_ref = p.slabs.size() * 16 * NMAX;
    p.ref.assign(n_ref, 0.0);
    p.scale.assign(n_ref, 0.0);
    std::vector<int> qc((size_t) (16 * sh.K));
    std::vector<float> dsc((size_t) (16 * n_blk));
    for (size_t si = 0; si < p.slabs.size(); ++si) {
        const int64_t s = p.slabs[si];
        for (int64_t b = 0; b < n_blk; ++b) {
            const uint8_t * blk = &p.w[(size_t) ((s * n_blk + b) * AIT5V_BLOCK_BYTES)];
            for (int row = 0; row < 16; ++row) {
                __half h;
                std::memcpy(&h, blk + 2 * row, 2);
                dsc[(size_t) (row * n_blk + b)] = __half2float(h);
                uint32_t cw[AIT5V_COARSE_ROW_WORDS];
                uint32_t fw[AIT5V_FINE_ROW_WORDS];
                std::memcpy(cw, blk + AIT5V_SCALE_BYTES + row * 4 * AIT5V_COARSE_ROW_WORDS, sizeof(cw));
                std::memcpy(fw, blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES + row * 4 * AIT5V_FINE_ROW_WORDS, sizeof(fw));
                for (int st = 0; st < AIT5V_STEPS_PER_BLOCK; ++st) {
                    const uint32_t c = ait5v_coarse_u32(ait5v_get_state(cw, st), st & 3);
                    const uint32_t q = c * 3u + ait5v_unpack_fine_sh3(fw + (st >> 3) * 3, st & 7);
                    for (int j = 0; j < 4; ++j) {
                        qc[(size_t) (row * sh.K + b * 512 + 4 * st + j)] = (int) ((q >> (8 * j)) & 0xFFu) - 118;
                    }
                }
            }
        }
        for (int row = 0; row < 16; ++row) {
            for (int n = 0; n < NMAX; ++n) {
                double y = 0.0, a = 0.0;
                for (int64_t b = 0; b < n_blk; ++b) {
                    const double d = dsc[(size_t) (row * n_blk + b)];
                    for (int hh = 0; hh < 2; ++hh) {
                        const int64_t k0 = b * 512 + hh * 256;
                        int64_t dot = 0, adot = 0;
                        for (int k = 0; k < 256; ++k) {
                            const int qv = qc[(size_t) (row * sh.K + k0 + k)];
                            const int xv = p.xq[(size_t) (n * sh.K + k0 + k)];
                            dot  += (int64_t) qv * xv;
                            adot += (int64_t) std::abs(qv) * std::abs(xv);
                        }
                        const double dx = p.xd[(size_t) (n * p.n_h256 + b * 2 + hh)];
                        y += d * dx * (double) dot;
                        a += std::fabs(d) * dx * (double) adot;
                    }
                }
                p.ref[(si * 16 + row) * NMAX + n]   = y;
                p.scale[(si * 16 + row) * NMAX + n] = a;
            }
        }
    }
}

static void free_problem(problem & p) {
    cudaFree(p.d_w); cudaFree(p.d_xq); cudaFree(p.d_xd); cudaFree(p.d_xs); cudaFree(p.d_y); cudaFree(p.d_y2);
}

static void run_wide(const problem & p, float * y, int64_t N, int mode, cudaStream_t s) {
    ggml_cuda_wide64_ait5v_mul_mat_raw(p.d_w, p.d_xq, p.d_xd, p.d_xs, y, p.sh.M, N, p.sh.K, p.ldy, mode, s);
}

// the 8-column verify kernel on each 8-column chunk (a trailing 1-column chunk is run as the last 2 columns, so the
// in-tree path never switches to the T=1 GEMV)
static void run_chunked8(const problem & p, float * y, int64_t N, int mode, cudaStream_t s) {
    for (int64_t c0 = 0; c0 < N; c0 += 8) {
        int64_t c = c0, n = std::min<int64_t>(8, N - c0);
        if (n == 1 && N >= 2) {
            c = N - 2;
            n = 2;
        }
#if defined(WIDE64_TEST_GGML_REF)
        if (n >= 2) {
            ggml_cuda_ait5v_mul_mat_raw(p.d_w, p.d_xq + c * p.sh.K, p.d_xd + c * p.n_h256, p.d_xs + c * p.n_h256,
                    y + c * p.ldy, p.sh.M, n, p.sh.K, p.ldy, mode, s);
            continue;
        }
#endif
        ggml_cuda_wide64_ait5v_mul_mat_raw(p.d_w, p.d_xq + c * p.sh.K, p.d_xd + c * p.n_h256, p.d_xs + c * p.n_h256,
                y + c * p.ldy, p.sh.M, n, p.sh.K, p.ldy, mode, s);
    }
}

static std::vector<float> fetch(const problem & p, const float * d_y, int64_t N) {
    std::vector<float> h((size_t) (N * p.ldy));
    CK(cudaMemcpy(h.data(), d_y, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
}

static bool same_bits(const problem & p, const std::vector<float> & a, const std::vector<float> & b, int64_t N, int64_t * n_bad) {
    int64_t bad = 0;
    for (int64_t n = 0; n < N; ++n) {
        bad += std::memcmp(&a[(size_t) (n * p.ldy)], &b[(size_t) (n * p.ldy)], (size_t) p.sh.M * sizeof(float)) != 0;
    }
    *n_bad = bad;
    return bad == 0;
}

static void check_parity(problem & p, cudaStream_t s) {
    static const int64_t Ns[] = { 1, 8, 16, 17, 24, 25, 32, 33, 40, 48, 49, 56, 64 };
    const size_t y_bytes = (size_t) (NMAX * p.ldy) * sizeof(float);
    for (int mode = 0; mode <= 1; ++mode) {
        for (const int64_t N : Ns) {
            CK(cudaMemsetAsync(p.d_y, 0xFF, y_bytes, s)); // NaN: a missing write cannot pass
            CK(cudaMemsetAsync(p.d_y2, 0xFF, y_bytes, s));
            run_wide(p, p.d_y, N, mode, s);
            run_chunked8(p, p.d_y2, N, mode, s);
            CK(cudaStreamSynchronize(s));
            const std::vector<float> y  = fetch(p, p.d_y, N);
            const std::vector<float> y8 = fetch(p, p.d_y2, N);
            int64_t n_bad = 0;
            const bool exact = same_bits(p, y, y8, N, &n_bad);

            double max_abs = 0.0, max_rel = 0.0, max_norm = 0.0;
            bool finite = true;
            for (size_t si = 0; si < p.slabs.size(); ++si) {
                for (int row = 0; row < 16; ++row) {
                    const int64_t m = p.slabs[si] * 16 + row;
                    for (int64_t n = 0; n < N; ++n) {
                        const double v   = y[(size_t) (n * p.ldy + m)];
                        const double r   = p.ref[(si * 16 + row) * NMAX + n];
                        const double sc  = p.scale[(si * 16 + row) * NMAX + n];
                        const double err = std::fabs(v - r);
                        finite   = finite && std::isfinite(v);
                        max_abs  = std::max(max_abs, err);
                        max_rel  = std::max(max_rel, err / std::max(std::fabs(r), 1e-3 * sc));
                        max_norm = std::max(max_norm, err / std::max(sc, 1e-30));
                    }
                }
            }
            const bool ok = exact && finite && max_norm <= 1e-5;
            g_fail += ok ? 0 : 1;
            std::printf("  %-12s mode %d N %2lld: vs 8-col verify %s (%lld cols differ) | vs host ref max_abs %.3e max_rel %.3e "
                    "err/abs-sum %.3e  %s\n", p.sh.name, mode, (long long) N, exact ? "bit-exact" : "DIFFERS", (long long) n_bad,
                    max_abs, max_rel, max_norm, ok ? "PASS" : "FAIL");

#if defined(WIDE64_TEST_GGML_REF)
            if (N > 16) {
                CK(cudaMemsetAsync(p.d_y2, 0xFF, y_bytes, s));
                ggml_cuda_ait5v_mul_mat_raw(p.d_w, p.d_xq, p.d_xd, p.d_xs, p.d_y2, p.sh.M, N, p.sh.K, p.ldy, mode, s);
                CK(cudaStreamSynchronize(s));
                const std::vector<float> yp = fetch(p, p.d_y2, N);
                double d_max = 0.0, y_max = 0.0;
                for (int64_t n = 0; n < N; ++n) {
                    for (int64_t m = 0; m < p.sh.M; ++m) {
                        const size_t i = (size_t) (n * p.ldy + m);
                        d_max = std::max(d_max, (double) std::fabs(y[i] - yp[i]));
                        y_max = std::max(y_max, (double) std::fabs(yp[i]));
                    }
                }
                const bool ok_p = std::isfinite(d_max) && d_max <= 1e-5 * std::max(y_max, 1e-30);
                g_fail += ok_p ? 0 : 1;
                std::printf("  %-12s mode %d N %2lld: vs in-tree prefill max_abs %.3e (max |y| %.3e)  %s\n", p.sh.name, mode,
                        (long long) N, d_max, y_max, ok_p ? "PASS" : "FAIL");
            }
#endif
        }
    }
}

static void check_graphs(problem & p, cudaStream_t s, int device) {
    static const int64_t Ns[] = { 1, 8, 16, 32, 64 };
    const size_t y_bytes = (size_t) (NMAX * p.ldy) * sizeof(float);
    wide64_graph_cache cache(1, 64);
    bool all_exact = true;
    for (const int64_t N : Ns) {
        CK(cudaMemsetAsync(p.d_y, 0xFF, y_bytes, s));
        run_wide(p, p.d_y, N, 0, s);
        CK(cudaStreamSynchronize(s));
        const std::vector<float> ye = fetch(p, p.d_y, N);
        for (int rep = 0; rep < 2; ++rep) { // capture, then replay
            CK(cudaMemsetAsync(p.d_y2, 0xFF, y_bytes, s));
            CK(cache.replay_or_capture(device, s, 1, (int32_t) N, [&]() { run_wide(p, p.d_y2, N, 0, s); }));
            CK(cudaStreamSynchronize(s));
            int64_t n_bad = 0;
            const bool exact = same_bits(p, ye, fetch(p, p.d_y2, N), N, &n_bad);
            all_exact = all_exact && exact;
            if (!exact) {
                std::printf("  graph N %lld rep %d: %lld columns differ from eager\n", (long long) N, rep, (long long) n_bad);
            }
        }
    }
    const auto st = cache.stats();
    const bool ok = all_exact && st.captures == 5 && st.hits == 5 && st.fallbacks == 0 && st.live_graphs == 5;
    g_fail += ok ? 0 : 1;
    std::printf("  graph cache (%s): replay %s eager, captures %llu hits %llu fallbacks %llu direct %llu live %llu  %s\n",
            p.sh.name, all_exact ? "bit-exact vs" : "DIFFERS from", (unsigned long long) st.captures,
            (unsigned long long) st.hits, (unsigned long long) st.fallbacks, (unsigned long long) st.direct,
            (unsigned long long) st.live_graphs, ok ? "PASS" : "FAIL");
    cache.invalidate_tag(2);
    const bool keep_ok = cache.stats().live_graphs == 5;
    cache.invalidate_tag(1);
    const bool inval_ok = cache.stats().live_graphs == 0;
    g_fail += (keep_ok && inval_ok) ? 0 : 1;
    std::printf("  graph cache invalidate_tag: %s\n", (keep_ok && inval_ok) ? "PASS" : "FAIL");
}

static double time_ms(cudaStream_t s, int iters, const std::function<void()> & fn) {
    for (int i = 0; i < 3; ++i) {
        fn();
    }
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0, s));
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    CK(cudaEventRecord(e1, s));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    return (double) ms / iters;
}

static void bench(problem & p, cudaStream_t s, int device, int iters, double peak_gbs) {
    static const int64_t Ns[] = { 1, 8, 16, 24, 32, 48, 64 };
    wide64_graph_cache cache(1, 64);
    const double w_gb = (double) p.w.size() / 1e9;
    std::printf("  %-12s M %lld K %lld, weights %.1f MB (no L2 flush; weights exceed L2)\n", p.sh.name, (long long) p.sh.M,
            (long long) p.sh.K, (double) p.w.size() / 1e6);
#if defined(WIDE64_TEST_GGML_REF)
    std::printf("     N   eager ms   GB/s   graph ms   GB/s   in-tree ms   GB/s\n");
#else
    std::printf("     N   eager ms   GB/s   graph ms   GB/s\n");
#endif
    for (const int64_t N : Ns) {
        const double te = time_ms(s, iters, [&]() { run_wide(p, p.d_y, N, 0, s); });
        const double tg = time_ms(s, iters, [&]() {
            CK(cache.replay_or_capture(device, s, 7, (int32_t) N, [&]() { run_wide(p, p.d_y, N, 0, s); }));
        });
        const double ge = w_gb / (te * 1e-3), gg = w_gb / (tg * 1e-3);
        std::printf("    %2lld   %8.4f %6.0f   %8.4f %6.0f", (long long) N, te, ge, tg, gg);
#if defined(WIDE64_TEST_GGML_REF)
        const double tr = time_ms(s, iters, [&]() {
            ggml_cuda_ait5v_mul_mat_raw(p.d_w, p.d_xq, p.d_xd, p.d_xs, p.d_y2, p.sh.M, N, p.sh.K, p.ldy, 0, s);
        });
        std::printf("   %10.4f %6.0f", tr, w_gb / (tr * 1e-3));
#endif
        // more than the card's DRAM bandwidth means the timing is broken, not the kernel fast
        if (peak_gbs > 0.0 && std::max(ge, gg) > 1.02 * peak_gbs) {
            std::printf("   SUSPECT: above the %.0f GB/s DRAM peak", peak_gbs);
        }
        std::printf("\n");
    }
}

int main(int argc, char ** argv) {
    bool quick = false, do_bench = true, do_graph = true;
    int iters = 20;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--quick") {
            quick = true;
        } else if (a == "--no-bench") {
            do_bench = false;
        } else if (a == "--no-graph") {
            do_graph = false;
        } else if (a == "--iters" && i + 1 < argc) {
            iters = std::max(1, std::atoi(argv[++i]));
        } else {
            std::fprintf(stderr, "usage: %s [--quick] [--iters N] [--no-bench] [--no-graph]\n", argv[0]);
            return 2;
        }
    }

    int device = 0;
    CK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, device));
    if (prop.major < 8) {
        std::printf("test-wide64-verify: SKIP (%s is SM %d.%d, needs >= 8.0)\n", prop.name, prop.major, prop.minor);
        return 0;
    }
    int mem_khz = 0, bus_bits = 0;
    (void) cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, device);
    (void) cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, device);
    const double peak_gbs = 2.0 * mem_khz * 1e3 * (bus_bits / 8.0) / 1e9;
    std::printf("test-wide64-verify: %s (SM %d.%d, %d SMs, DRAM peak %.0f GB/s)\n", prop.name, prop.major, prop.minor,
            prop.multiProcessorCount, peak_gbs);

    std::vector<shape_t> shapes = {
        { "attn_qkv",    6656,  4096 },
        { "attn_o",      4096,  4096 },
        { "ffn_gate_up", 19968, 4096 },
        { "ffn_down",    4096,  19968 },
    };
    if (quick) {
        shapes = { { "attn_qkv", 6656, 4096 }, { "ffn_down_k4k", 4096, 4096 } };
    }
    for (const auto & sh : shapes) {
        if (sh.K % 512 != 0 || sh.M % 16 != 0) {
            std::fprintf(stderr, "bad shape %s\n", sh.name);
            return 1;
        }
    }

    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    uint64_t seed = 1;
    for (const auto & sh : shapes) {
        problem p;
        make_problem(p, sh, seed++);
        std::printf("[parity] %s M %lld K %lld\n", sh.name, (long long) sh.M, (long long) sh.K);
        check_parity(p, s);
        if (do_graph) {
            check_graphs(p, s, device);
        }
        if (do_bench) {
            std::printf("[bench]\n");
            bench(p, s, device, iters, peak_gbs);
        }
        free_problem(p);
    }
    CK(cudaStreamDestroy(s));

    std::printf("wide launches counted: %llu\n", (unsigned long long) ggml_cuda_wide64_fire_count(0));
    if (g_fail != 0) {
        std::printf("test-wide64-verify: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test-wide64-verify: OK\n");
    return 0;
}
