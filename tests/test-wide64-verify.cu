// Wide verify (ggml/src/ggml-cuda/wide64-verify.cu) parity, CUDA graph cache and microbench for GGML_TYPE_AIT5V_U2_512.
//
// Build from the repository root (one command, no ggml libraries needed):
//   nvcc -std=c++17 -O3 -arch=sm_86 -Iggml/include tests/test-wide64-verify.cu -o test-wide64-verify
// Optional: also compare against the in-tree kernels of ait5v.cu (bit-exact vs the N <= 16 verify kernel on 8-column
// chunks, tolerance vs the N > 16 prefill kernel and its timing) by linking a CUDA build of ggml:
//   nvcc -std=c++17 -O3 -arch=sm_86 -Iggml/include -DWIDE64_TEST_GGML_REF tests/test-wide64-verify.cu -o test-wide64-verify -Lbuild/bin -lggml-cuda -lggml-base -Xlinker -rpath=build/bin
// Run (needs an NVIDIA GPU with SM >= 8.0; pin it with CUDA_VISIBLE_DEVICES):
//   ./test-wide64-verify [--quick] [--iters N] [--no-bench] [--no-graph] [--flag-off]
//
// Checks on the Muse Glimmer 30B shapes and one with a partial 64-row tile:
//   - single MUL_MATs at N in {1, 8, 16, 17, 24, 25, 32, 33, 40, 48, 49, 56, 64}, modes 0 and 1: N <= 32 bit-identical to the
//     8-column verify kernel per column, N > 32 close to it (and bit-identical to the in-tree prefill kernel when linked);
//     sampled slabs match a host reference built from the format's own CPU decoder (ggml-ait5v.h), exact integer dots and a
//     double epilogue, within 1e-5 of the absolute-sum scale of each output;
//   - fused GLU (4 ops) and groups at N in {17, 24, 25, 32, 33, 48, 49, 64}: bit-identical to the single launches (+ the same
//     glu_eval on the device), the GLU also close to a host double GLU;
//   - nothing is written outside the M x N output;
//   - the graph cache: capture + replay of every launch kind is bit-identical to eager launches, no fallbacks; the env-gated
//     entries never replay a graph of other arguments. --flag-off (separate run, no GPU work): they all refuse.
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
    bool glu;                   // also test a fused GLU with this gate / up shape
    std::vector<int64_t> group; // and a group with these row counts
};

static std::vector<uint8_t> make_weights(rng64 & r, int64_t M, int64_t K) {
    const int64_t n_blocks = (M / 16) * (K / 512);
    std::vector<uint8_t> w((size_t) (n_blocks * AIT5V_BLOCK_BYTES));
    for (size_t i = 0; i + 8 <= w.size(); i += 8) {
        const uint64_t v = r.next();
        std::memcpy(&w[i], &v, 8);
    }
    for (int64_t b = 0; b < n_blocks; ++b) {
        uint8_t * blk = &w[(size_t) b * AIT5V_BLOCK_BYTES];
        for (int row = 0; row < 16; ++row) {
            const float d = (float) ((0.004 + 0.008 * r.uni()) * (r.uni() < 0.1 ? -1.0 : 1.0));
            const __half h = __float2half(d);
            std::memcpy(blk + 2 * row, &h, 2);
        }
    }
    return w;
}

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

    p.w = make_weights(r, sh.M, sh.K);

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

// members of a grouped launch on the activations of a problem; member i writes to y + off
struct member_t {
    int64_t   M, ldy, off;
    uint8_t * d_w;
};

struct group_t {
    std::vector<member_t> m;
    int64_t floats = 0;
};

static group_t make_group(const std::vector<int64_t> & Ms, int64_t K, uint64_t seed) {
    group_t g;
    rng64 r(seed);
    for (const int64_t M : Ms) {
        const std::vector<uint8_t> w = make_weights(r, M, K);
        member_t m = { M, M + 16, g.floats, nullptr };
        CK(cudaMalloc(&m.d_w, w.size()));
        CK(cudaMemcpy(m.d_w, w.data(), w.size(), cudaMemcpyHostToDevice));
        g.floats += NMAX * m.ldy;
        g.m.push_back(m);
    }
    return g;
}

static void free_group(group_t & g) {
    for (auto & m : g.m) {
        cudaFree(m.d_w);
    }
    g.m.clear();
}

struct dbuf {
    float * d = nullptr;
    int64_t n = 0;
    explicit dbuf(int64_t n_) : n(n_) { CK(cudaMalloc(&d, (size_t) n * sizeof(float))); }
    ~dbuf() { cudaFree(d); }
    dbuf(const dbuf &) = delete;
    dbuf & operator=(const dbuf &) = delete;
    void poison(cudaStream_t s) { CK(cudaMemsetAsync(d, 0xFF, (size_t) n * sizeof(float), s)); } // NaN: a missing write cannot pass
};

static std::vector<float> fetch(const float * d, int64_t n) {
    std::vector<float> h((size_t) n);
    CK(cudaMemcpy(h.data(), d, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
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

// single MUL_MAT of another weight on the activations of p; in_tree = the ait5v.cu kernels (N > 16: prefill)
static void run_dense(const problem & p, const uint8_t * d_w, int64_t M, float * y, int64_t ldy, int64_t N, bool in_tree, cudaStream_t s) {
#if defined(WIDE64_TEST_GGML_REF)
    if (in_tree) {
        ggml_cuda_ait5v_mul_mat_raw(d_w, p.d_xq, p.d_xd, p.d_xs, y, M, N, p.sh.K, ldy, 0, s);
        return;
    }
#else
    (void) in_tree;
#endif
    ggml_cuda_wide64_ait5v_mul_mat_raw(d_w, p.d_xq, p.d_xd, p.d_xs, y, M, N, p.sh.K, ldy, 0, s);
}

static constexpr float GLU_ALPHA = 1.702f;
static constexpr float GLU_LIMIT = 7.0f;

static void run_glu(const problem & p, const uint8_t * d_up, float * y, int64_t N, int op, cudaStream_t s) {
    ggml_cuda_wide64_ait5v_glu_raw(p.d_w, d_up, y, p.ldy, p.sh.M, N, p.sh.K, p.d_xq, p.d_xd, p.d_xs, op, GLU_ALPHA, GLU_LIMIT, s);
}

struct group_ptrs {
    std::vector<const uint8_t *> W;
    std::vector<float *>         Y;
    std::vector<int64_t>         ldy, M;
    group_ptrs(const group_t & g, float * y) {
        for (const auto & m : g.m) {
            W.push_back(m.d_w);
            Y.push_back(y + m.off);
            ldy.push_back(m.ldy);
            M.push_back(m.M);
        }
    }
};

static void run_group(const problem & p, const group_t & g, float * y, int64_t N, cudaStream_t s) {
    const group_ptrs a(g, y);
    ggml_cuda_wide64_ait5v_group_raw(a.W.data(), a.Y.data(), a.ldy.data(), a.M.data(), (int) g.m.size(), N, p.sh.K,
            p.d_xq, p.d_xd, p.d_xs, s);
}

static void run_group_separate(const problem & p, const group_t & g, float * y, int64_t N, bool in_tree, cudaStream_t s) {
    for (const auto & m : g.m) {
        run_dense(p, m.d_w, m.M, y + m.off, m.ldy, N, in_tree, s);
    }
}

// the kernels' own glu_eval on separately computed gate / up outputs (host libm rounds differently)
static __global__ void k_glu_ref(const float * gate, const float * up, float * y, int64_t ldy, int M, int op, float alpha, float limit) {
    const int m = blockIdx.x * 256 + threadIdx.x;
    if (m < M) {
        const int64_t i = (int64_t) blockIdx.y * ldy + m;
        y[i] = wide64_kern::glu_eval(op, gate[i], up[i], alpha, limit);
    }
}

static void run_glu_ref(const float * gate, const float * up, float * y, int64_t ldy, int64_t M, int64_t N, int op, cudaStream_t s) {
    k_glu_ref<<<dim3((unsigned) ((M + 255) / 256), (unsigned) N), 256, 0, s>>>(gate, up, y, ldy, (int) M, op, GLU_ALPHA, GLU_LIMIT);
    CK(cudaGetLastError());
}

static double host_glu(int op, double g, double u) {
    const double L = GLU_LIMIT;
    switch (op) {
        case GGML_CUDA_AIT5V_GLU_SWIGLU: return g / (1.0 + std::exp(-g)) * u;
        case GGML_CUDA_AIT5V_GLU_GEGLU:  return 0.5 * g * (1.0 + std::tanh(0.79788456080286535587989211986876 * g * (1.0 + 0.044715 * g * g))) * u;
        case GGML_CUDA_AIT5V_GLU_SWIGLU_OAI:
            g = std::min(g, L);
            return g / (1.0 + std::exp(-g * (double) GLU_ALPHA)) * (1.0 + std::max(std::min(u, L), -L));
        default:
            g = std::min(g, L);
            return g / (1.0 + std::exp(-g)) * std::max(std::min(u, L), -L);
    }
}

struct cmp_t {
    int64_t bad_cols = 0;   // columns that are not bit-identical
    double  max_abs  = 0.0;
    double  max_ref  = 0.0;
    bool    finite   = true;
    bool near(double tol) const { return finite && max_abs <= tol * std::max(max_ref, 1e-30); }
};

static cmp_t compare(const float * y, const float * ref, int64_t M, int64_t ldy, int64_t N) {
    cmp_t c;
    for (int64_t n = 0; n < N; ++n) {
        const float * a = y + n * ldy, * b = ref + n * ldy;
        c.bad_cols += std::memcmp(a, b, (size_t) M * sizeof(float)) != 0;
        for (int64_t m = 0; m < M; ++m) {
            c.finite  = c.finite && std::isfinite(a[m]) && std::isfinite(b[m]);
            c.max_abs = std::max(c.max_abs, (double) std::fabs(a[m] - b[m]));
            c.max_ref = std::max(c.max_ref, (double) std::fabs(b[m]));
        }
    }
    return c;
}

// the poison of rows M..ldy-1 and columns N..NMAX-1 must survive
static bool outside_untouched(const float * y, int64_t M, int64_t ldy, int64_t N) {
    for (int64_t n = 0; n < NMAX; ++n) {
        for (int64_t m = n < N ? M : 0; m < ldy; ++m) {
            uint32_t v;
            std::memcpy(&v, y + n * ldy + m, 4);
            if (v != 0xFFFFFFFFu) {
                return false;
            }
        }
    }
    return true;
}

static const char * verdict(bool ok) {
    g_fail += ok ? 0 : 1;
    return ok ? "PASS" : "FAIL";
}

static void check_parity(problem & p, cudaStream_t s) {
    static const int64_t Ns[] = { 1, 8, 16, 17, 24, 25, 32, 33, 40, 48, 49, 56, 64 };
    const int64_t n_y = NMAX * p.ldy;
    for (int mode = 0; mode <= 1; ++mode) {
        for (const int64_t N : Ns) {
            CK(cudaMemsetAsync(p.d_y, 0xFF, (size_t) n_y * sizeof(float), s)); // NaN: a missing write cannot pass
            CK(cudaMemsetAsync(p.d_y2, 0xFF, (size_t) n_y * sizeof(float), s));
            run_wide(p, p.d_y, N, mode, s);
            run_chunked8(p, p.d_y2, N, mode, s);
            CK(cudaStreamSynchronize(s));
            const std::vector<float> y  = fetch(p.d_y, n_y);
            const std::vector<float> y8 = fetch(p.d_y2, n_y);
            const cmp_t c = compare(y.data(), y8.data(), p.sh.M, p.ldy, N);
            // N > 32 sums the H256 blocks in the prefill order, so it only has to be close to the 8-column kernel
            const bool ok8   = N <= 32 ? (c.finite && c.bad_cols == 0) : c.near(1e-5);
            const bool clean = outside_untouched(y.data(), p.sh.M, p.ldy, N);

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
            const bool ok = ok8 && clean && finite && max_norm <= 1e-5;
            std::printf("  %-16s mode %d N %2lld: vs 8-col verify %lld cols differ, max_abs %.3e | vs host ref max_abs %.3e max_rel %.3e "
                    "err/abs-sum %.3e%s  %s\n", p.sh.name, mode, (long long) N, (long long) c.bad_cols, c.max_abs,
                    max_abs, max_rel, max_norm, clean ? "" : " | WROTE OUTSIDE M x N", verdict(ok));

#if defined(WIDE64_TEST_GGML_REF)
            if (N > 16) {
                CK(cudaMemsetAsync(p.d_y2, 0xFF, (size_t) n_y * sizeof(float), s));
                ggml_cuda_ait5v_mul_mat_raw(p.d_w, p.d_xq, p.d_xd, p.d_xs, p.d_y2, p.sh.M, N, p.sh.K, p.ldy, mode, s);
                CK(cudaStreamSynchronize(s));
                const std::vector<float> yp = fetch(p.d_y2, n_y);
                const cmp_t cp = compare(y.data(), yp.data(), p.sh.M, p.ldy, N);
                // N > 32: same integer sums, epilogue and H256 order as the prefill kernel
                const bool ok_p = cp.near(1e-5) && cp.max_abs <= 1e-3 && (N <= 32 || cp.bad_cols == 0);
                std::printf("  %-16s mode %d N %2lld: vs in-tree prefill %lld cols differ, max_abs %.3e (max |y| %.3e)  %s\n", p.sh.name,
                        mode, (long long) N, (long long) cp.bad_cols, cp.max_abs, cp.max_ref, verdict(ok_p));
            }
#endif
        }
    }
}

static const int64_t WIDE_NS[] = { 17, 24, 25, 32, 33, 48, 49, 64 };

// fused GLU (gate = the weights of p) vs the single launches + glu_eval: bit-exact at every N, both paths share the arithmetic
static void check_glu(const problem & p, const uint8_t * d_up, cudaStream_t s) {
    static const char * op_name[4] = { "swiglu", "geglu", "swiglu_oai", "swiglu_clamp" };
    const int64_t n_y = NMAX * p.ldy;
    dbuf gate(n_y), up(n_y), ref(n_y), y(n_y);
    for (const int64_t N : WIDE_NS) {
        run_dense(p, p.d_w, p.sh.M, gate.d, p.ldy, N, false, s);
        run_dense(p, d_up,  p.sh.M, up.d,   p.ldy, N, false, s);
        CK(cudaStreamSynchronize(s));
        const std::vector<float> hg = fetch(gate.d, n_y), hu = fetch(up.d, n_y);
        for (int op = 0; op < 4; ++op) {
            y.poison(s);
            ref.poison(s);
            run_glu(p, d_up, y.d, N, op, s);
            run_glu_ref(gate.d, up.d, ref.d, p.ldy, p.sh.M, N, op, s);
            CK(cudaStreamSynchronize(s));
            const std::vector<float> hy = fetch(y.d, n_y), hr = fetch(ref.d, n_y);
            const cmp_t c = compare(hy.data(), hr.data(), p.sh.M, p.ldy, N);
            const bool clean = outside_untouched(hy.data(), p.sh.M, p.ldy, N);
            double h_err = 0.0, h_max = 0.0;
            for (int64_t n = 0; n < N; ++n) {
                for (int64_t m = 0; m < p.sh.M; ++m) {
                    const size_t i = (size_t) (n * p.ldy + m);
                    const double h = host_glu(op, hg[i], hu[i]);
                    h_err = std::max(h_err, std::fabs(hy[i] - h));
                    h_max = std::max(h_max, std::fabs(h));
                }
            }
            const bool ok = c.finite && c.bad_cols == 0 && clean && h_err <= 1e-5 * h_max;
            std::printf("  %-16s %-12s N %2lld: vs separate gate/up + glu %lld cols differ | vs host glu max_abs %.3e (max |y| %.3e)%s  %s\n",
                    p.sh.name, op_name[op], (long long) N, (long long) c.bad_cols, h_err, h_max,
                    clean ? "" : " | WROTE OUTSIDE M x N", verdict(ok));
        }
    }
}

static void check_group(const problem & p, const group_t & g, cudaStream_t s) {
    dbuf y(g.floats), ref(g.floats);
    for (const int64_t N : WIDE_NS) {
        y.poison(s);
        ref.poison(s);
        run_group(p, g, y.d, N, s);
        run_group_separate(p, g, ref.d, N, false, s);
        CK(cudaStreamSynchronize(s));
        const std::vector<float> hy = fetch(y.d, g.floats), hr = fetch(ref.d, g.floats);
        for (const auto & m : g.m) {
            const cmp_t c = compare(hy.data() + m.off, hr.data() + m.off, m.M, m.ldy, N);
            const bool clean = outside_untouched(hy.data() + m.off, m.M, m.ldy, N);
            std::printf("  group of %d, member M %5lld K %lld N %2lld: vs single launch %lld cols differ%s  %s\n", (int) g.m.size(),
                    (long long) m.M, (long long) p.sh.K, (long long) N, (long long) c.bad_cols, clean ? "" : " | WROTE OUTSIDE M x N",
                    verdict(c.finite && c.bad_cols == 0 && clean));
        }
    }
}

// one launch kind for the graph checks: writes n_y floats at y
struct launch_kind {
    const char * name;
    int64_t      n_y;
    std::function<void(float * y, int64_t N)> run;
};

static std::vector<launch_kind> launch_kinds(const problem & p, const uint8_t * d_up, const group_t * g, cudaStream_t s) {
    std::vector<launch_kind> k;
    k.push_back({ "dense", NMAX * p.ldy, [&p, s](float * y, int64_t N) { run_wide(p, y, N, 0, s); } });
    if (d_up != nullptr) {
        k.push_back({ "glu", NMAX * p.ldy, [&p, d_up, s](float * y, int64_t N) { run_glu(p, d_up, y, N, GGML_CUDA_AIT5V_GLU_SWIGLU, s); } });
    }
    if (g != nullptr) {
        k.push_back({ "group", g->floats, [&p, g, s](float * y, int64_t N) { run_group(p, *g, y, N, s); } });
    }
    return k;
}

static void check_graphs(const problem & p, const uint8_t * d_up, const group_t * g, cudaStream_t s, int device) {
    static const int64_t Ns[] = { 1, 8, 16, 32, 48, 64 };
    const std::vector<launch_kind> kinds = launch_kinds(p, d_up, g, s);
    const uint64_t want = 6 * kinds.size();
    wide64_graph_cache cache(1, 64);
    bool all_exact = true;
    for (size_t k = 0; k < kinds.size(); ++k) {
        dbuf ye(kinds[k].n_y), yg(kinds[k].n_y);
        for (const int64_t N : Ns) {
            ye.poison(s);
            kinds[k].run(ye.d, N);
            CK(cudaStreamSynchronize(s));
            const std::vector<float> he = fetch(ye.d, ye.n);
            for (int rep = 0; rep < 2; ++rep) { // capture, then replay
                yg.poison(s);
                CK(cache.replay_or_capture(device, s, 1 + k, (int32_t) N, [&]() { kinds[k].run(yg.d, N); }));
                CK(cudaStreamSynchronize(s));
                const std::vector<float> hg = fetch(yg.d, yg.n);
                if (std::memcmp(he.data(), hg.data(), he.size() * sizeof(float)) != 0) {
                    all_exact = false;
                    std::printf("  graph %s N %lld rep %d: differs from eager\n", kinds[k].name, (long long) N, rep);
                }
            }
        }
    }
    const auto st = cache.stats();
    const bool ok = all_exact && st.captures == want && st.hits == want && st.fallbacks == 0 && st.live_graphs == want;
    std::printf("  graph cache (%s, %d launch kinds): replay %s eager, captures %llu hits %llu fallbacks %llu direct %llu live %llu  %s\n",
            p.sh.name, (int) kinds.size(), all_exact ? "bit-exact vs" : "DIFFERS from", (unsigned long long) st.captures,
            (unsigned long long) st.hits, (unsigned long long) st.fallbacks, (unsigned long long) st.direct,
            (unsigned long long) st.live_graphs, verdict(ok));
    cache.invalidate_tag(100);
    const bool keep_ok = cache.stats().live_graphs == want;
    cache.invalidate_tag(1);
    const bool inval_ok = cache.stats().live_graphs == want - 6;
    std::printf("  graph cache invalidate_tag: %s\n", verdict(keep_ok && inval_ok));
}

// the env-gated entries with graph replay on (main sets both switches): row limits, counters, and no stale replay when
// only a scalar or an output pointer changes
static void check_try(const problem & p, const uint8_t * d_up, const group_t & g, cudaStream_t s, int device) {
    ggml_cuda_wide64_graph_clear();
    ggml_cuda_wide64_graph_stats_t s0, s1;
    ggml_cuda_wide64_graph_stats(&s0);
    const uint64_t glu0 = ggml_cuda_wide64_glu_fire_count(24), grp0 = ggml_cuda_wide64_group_fire_count(40);
    bool ok = true;

    const int64_t n_y = NMAX * p.ldy;
    dbuf y(n_y), ref(n_y);
    auto glu_try = [&](int64_t N, float alpha) {
        return ggml_cuda_wide64_ait5v_glu_try(p.d_w, d_up, y.d, p.ldy, p.sh.M, N, p.sh.K, p.d_xq, p.d_xd, p.d_xs,
                GGML_CUDA_AIT5V_GLU_SWIGLU_OAI, alpha, GLU_LIMIT, device, s);
    };
    for (const float alpha : { 1.702f, 1.702f, 1.25f }) {
        y.poison(s);
        ref.poison(s);
        ok = glu_try(24, alpha) && ok;
        ggml_cuda_wide64_ait5v_glu_raw(p.d_w, d_up, ref.d, p.ldy, p.sh.M, 24, p.sh.K, p.d_xq, p.d_xd, p.d_xs,
                GGML_CUDA_AIT5V_GLU_SWIGLU_OAI, alpha, GLU_LIMIT, s);
        CK(cudaStreamSynchronize(s));
        ok = compare(fetch(y.d, n_y).data(), fetch(ref.d, n_y).data(), p.sh.M, p.ldy, 24).bad_cols == 0 && ok;
    }

    dbuf ya(g.floats), yb(g.floats), yr(g.floats);
    auto group_try = [&](float * out, int64_t N) {
        const group_ptrs a(g, out);
        return ggml_cuda_wide64_ait5v_group_try(a.W.data(), a.Y.data(), a.ldy.data(), a.M.data(), (int) g.m.size(), N, p.sh.K,
                p.d_xq, p.d_xd, p.d_xs, device, s);
    };
    yr.poison(s);
    run_group(p, g, yr.d, 40, s);
    for (dbuf * out : { &ya, &ya, &yb }) {
        out->poison(s);
        ok = group_try(out->d, 40) && ok;
        CK(cudaStreamSynchronize(s));
        const std::vector<float> a = fetch(out->d, g.floats), b = fetch(yr.d, g.floats);
        ok = std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0 && ok;
    }

    for (const int64_t N : { (int64_t) 16, (int64_t) 65 }) {
        ok = !glu_try(N, 1.702f) && !group_try(ya.d, N) &&
             !ggml_cuda_wide64_ait5v_verify_try(p.d_w, p.d_xq, p.d_xd, p.d_xs, y.d, p.sh.M, N, p.sh.K, p.ldy, 0, device, s) && ok;
    }
    ggml_cuda_wide64_graph_stats(&s1);
    // the raw calls count too: 3 try + 3 raw GLUs, 3 try + 1 raw groups
    const bool counts = s1.captures - s0.captures == 4 && s1.hits - s0.hits == 2 && s1.fallbacks == s0.fallbacks &&
                        ggml_cuda_wide64_glu_fire_count(24) - glu0 == 6 && ggml_cuda_wide64_group_fire_count(40) - grp0 == 4;
    std::printf("  try entries (%s): outputs and row limits %s, captures %llu hits %llu  %s\n", p.sh.name, ok ? "ok" : "WRONG",
            (unsigned long long) (s1.captures - s0.captures), (unsigned long long) (s1.hits - s0.hits), verdict(ok && counts));
    ggml_cuda_wide64_graph_clear();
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

static const int64_t BENCH_NS[] = { 16, 24, 32, 48, 64 };

static void bench(problem & p, cudaStream_t s, int device, int iters, double peak_gbs, size_t l2_bytes) {
    wide64_graph_cache cache(1, 64);
    const double w_gb = (double) p.w.size() / 1e9;
    const bool in_l2 = p.w.size() < 2 * l2_bytes;
    std::printf("  %-16s M %lld K %lld, weights %.1f MB (no L2 flush; weights %s L2)\n", p.sh.name, (long long) p.sh.M,
            (long long) p.sh.K, (double) p.w.size() / 1e6, in_l2 ? "may stay in" : "exceed");
#if defined(WIDE64_TEST_GGML_REF)
    std::printf("     N   eager ms   GB/s   graph ms   GB/s   in-tree ms   GB/s\n");
#else
    std::printf("     N   eager ms   GB/s   graph ms   GB/s\n");
#endif
    for (const int64_t N : BENCH_NS) {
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
        if (!in_l2 && peak_gbs > 0.0 && std::max(ge, gg) > 1.02 * peak_gbs) {
            std::printf("   SUSPECT: above the %.0f GB/s DRAM peak", peak_gbs);
        }
        std::printf("\n");
    }
}

// fused vs separate launches; in-tree = the ait5v.cu kernel per weight (+ the same elementwise GLU)
static void bench_fused(const char * name, int iters, cudaStream_t s, const std::function<void(int64_t)> & fused,
        const std::function<void(int64_t, bool)> & separate) {
#if defined(WIDE64_TEST_GGML_REF)
    std::printf("  %s\n     N   fused ms   separate ms   in-tree separate ms\n", name);
#else
    std::printf("  %s\n     N   fused ms   separate ms\n", name);
#endif
    for (const int64_t N : BENCH_NS) {
        std::printf("    %2lld   %8.4f   %11.4f", (long long) N, time_ms(s, iters, [&]() { fused(N); }),
                time_ms(s, iters, [&]() { separate(N, false); }));
#if defined(WIDE64_TEST_GGML_REF)
        std::printf("   %19.4f", time_ms(s, iters, [&]() { separate(N, true); }));
#endif
        std::printf("\n");
    }
}

static void bench_glu(const problem & p, const uint8_t * d_up, cudaStream_t s, int iters) {
    dbuf gate(NMAX * p.ldy), up(NMAX * p.ldy), y(NMAX * p.ldy);
    bench_fused("fused GLU (swiglu) vs gate + up + elementwise GLU", iters, s,
            [&](int64_t N) { run_glu(p, d_up, y.d, N, GGML_CUDA_AIT5V_GLU_SWIGLU, s); },
            [&](int64_t N, bool in_tree) {
                run_dense(p, p.d_w, p.sh.M, gate.d, p.ldy, N, in_tree, s);
                run_dense(p, d_up,  p.sh.M, up.d,   p.ldy, N, in_tree, s);
                run_glu_ref(gate.d, up.d, y.d, p.ldy, p.sh.M, N, GGML_CUDA_AIT5V_GLU_SWIGLU, s);
            });
}

static void bench_group(const problem & p, const group_t & g, cudaStream_t s, int iters) {
    dbuf y(g.floats);
    bench_fused("group vs one launch per member", iters, s,
            [&](int64_t N) { run_group(p, g, y.d, N, s); },
            [&](int64_t N, bool in_tree) { run_group_separate(p, g, y.d, N, in_tree, s); });
}

static void set_env(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// GGML_CUDA_WIDE64_VERIFY=0 wins over LLAMA_SPEC_WIDE64=1: every entry refuses before it looks at its arguments
static int check_flag_off() {
    set_env("GGML_CUDA_WIDE64_VERIFY", "0");
    set_env("LLAMA_SPEC_WIDE64", "1");
    bool ok = !ggml_cuda_wide64_verify_enabled();
    for (int64_t N = 17; N <= 64; ++N) {
        ok = ok && !ggml_cuda_wide64_ait5v_verify_try(nullptr, nullptr, nullptr, nullptr, nullptr, 64, N, 512, 64, 0, 0, nullptr) &&
             !ggml_cuda_wide64_ait5v_group_try(nullptr, nullptr, nullptr, nullptr, 2, N, 512, nullptr, nullptr, nullptr, 0, nullptr) &&
             !ggml_cuda_wide64_ait5v_glu_try(nullptr, nullptr, nullptr, 64, 64, N, 512, nullptr, nullptr, nullptr, 0, 0.0f, 0.0f, 0, nullptr);
    }
    ok = ok && ggml_cuda_wide64_fire_count(0) + ggml_cuda_wide64_group_fire_count(0) + ggml_cuda_wide64_glu_fire_count(0) == 0;
    std::printf("test-wide64-verify --flag-off: %s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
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
        } else if (a == "--flag-off") {
            return check_flag_off();
        } else if (a == "--iters" && i + 1 < argc) {
            iters = std::max(1, std::atoi(argv[++i]));
        } else {
            std::fprintf(stderr, "usage: %s [--quick] [--iters N] [--no-bench] [--no-graph] [--flag-off]\n", argv[0]);
            return 2;
        }
    }
    // for the *_try entries; both are read once, on first use
    set_env("GGML_CUDA_WIDE64_VERIFY", "1");
    set_env("GGML_CUDA_WIDE64_GRAPH", "1");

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

    // Muse Glimmer 30B shapes; odd_slab has a partial 64-row tile
    std::vector<shape_t> shapes = {
        { "odd_slab",         80,    1024,  true,  { 80, 48, 256 } },
        { "attn_qkv_real",    4096,  6656,  false, { 4096, 256, 256 } },
        { "attn_kv_real",     256,   6656,  true,  { 48, 256 } },
        { "attn_o_real",      6656,  4096,  false, {} },
        { "ffn_gate_up_real", 19968, 6656,  true,  {} },
        { "ffn_down_real",    6656,  19968, false, {} },
    };
    if (quick) {
        shapes.resize(3);
    }

    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    uint64_t seed = 1;
    for (const auto & sh : shapes) {
        problem p;
        make_problem(p, sh, seed++);
        uint8_t * d_up = nullptr;
        if (sh.glu) {
            rng64 r(1000 + seed);
            const std::vector<uint8_t> w = make_weights(r, sh.M, sh.K);
            CK(cudaMalloc(&d_up, w.size()));
            CK(cudaMemcpy(d_up, w.data(), w.size(), cudaMemcpyHostToDevice));
        }
        group_t g = make_group(sh.group, sh.K, 2000 + seed);
        const bool grp = !g.m.empty();

        std::printf("[parity] %s M %lld K %lld\n", sh.name, (long long) sh.M, (long long) sh.K);
        check_parity(p, s);
        if (sh.glu) {
            check_glu(p, d_up, s);
        }
        if (grp) {
            check_group(p, g, s);
        }
        if (do_graph) {
            check_graphs(p, d_up, grp ? &g : nullptr, s, device);
            if (sh.glu && grp) {
                check_try(p, d_up, g, s, device);
            }
        }
        if (do_bench) {
            std::printf("[bench]\n");
            bench(p, s, device, iters, peak_gbs, (size_t) std::max(0, prop.l2CacheSize));
            if (sh.glu) {
                bench_glu(p, d_up, s, iters);
            }
            if (grp) {
                bench_group(p, g, s, iters);
            }
        }
        free_group(g);
        cudaFree(d_up);
        free_problem(p);
    }
    CK(cudaStreamDestroy(s));

    std::printf("wide launches counted: %llu single, %llu grouped, %llu fused GLU\n", (unsigned long long) ggml_cuda_wide64_fire_count(0),
            (unsigned long long) ggml_cuda_wide64_group_fire_count(0), (unsigned long long) ggml_cuda_wide64_glu_fire_count(0));
    if (g_fail != 0) {
        std::printf("test-wide64-verify: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test-wide64-verify: OK\n");
    return 0;
}
