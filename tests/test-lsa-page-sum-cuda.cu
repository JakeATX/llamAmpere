// CUDA side of test-lsa-page-sum.
//
// lsa_sel_parity_cuda (--test / --parity-only with a GPU): every select variant (legacy, fast histogram, wide CTAs,
// shared-once, two-threshold prefilter incl. forced fallback, fused sub-page prefilter, rerank, dual-box / hybrid z-max
// select and rerank) against the CPU op on the same inputs, and a prefilter select and a dual-box / hybrid select
// captured in CUDA graphs and replayed on new inputs.
//
// lsa_page_bench_cuda (--bench): per-layer LSA pick cost on one CUDA device. Real budgets: keep = 0.195 n_kv cells,
// ku = keep/B blocks, kc = ceil(2 keep/B) (REFINE_MULT 2). Clocks are warmed with a spin kernel first (the measured SM
// clock is logged before and after). Every iteration runs the arms in a random order with the L2 flushed before each
// arm; median, IQR and p90 over --iters. --graph times each arm's L-layer sequence as one captured CUDA graph.
//   selector only: legacy / FAST / WIDE / FAST+WIDE / SHARED_ONCE / prefilter over precomputed scores at 784, 2048,
//                  8192 (128-cell pages at 100K/256K/1M) and 6272, 16384, 65536 units (16-cell units)
//   full routing:  mmvq + two selects (legacy selector, shipped shape), the same with the new selector, collapsed
//                  (one select, compact positions), Q8 unit logsumexp + one select, 32 B page select (+ writer),
//                  sub-page 256 B: direct select, fused prefilter, x2 rerank, score only, writer, writer + rerank;
//                  dual-box 272 B and hybrid 528 B: select, select via the prefilter, x2 rerank, score only, writers

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"

#include "../ggml/src/ggml-cuda/common.cuh"
#include "../ggml/src/ggml-cuda/mmvq.cuh"
#include "../ggml/src/ggml-cuda/lsa-select.cuh"
#include "../ggml/src/ggml-cuda/lsa-prethresh.cuh"
#include "../ggml/src/ggml-lsa-page.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CK(call) do { \
    const cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        std::exit(1); \
    } \
} while (0)

namespace {

// -------------------------------------------------------------------------------------------------------------------
// shared helpers

struct gctx {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_cgraph *         gf  = nullptr;
    explicit gctx(size_t n_tensors = 64) {
        ggml_init_params ip = { n_tensors*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        gf  = ggml_new_graph(ctx);
    }
    ~gctx() {
        if (buf) { ggml_backend_buffer_free(buf); }
        ggml_free(ctx);
    }
};

struct gin {
    ggml_tensor * t;
    const void *  data;
    size_t        size;
};

bool run_graph(ggml_backend_t be, gctx & g, const std::vector<gin> & in, const std::vector<ggml_tensor *> & out,
        std::vector<std::vector<float>> & res) {
    for (ggml_tensor * o : out) {
        ggml_build_forward_expand(g.gf, o);
    }
    g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, be);
    if (!g.buf) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    for (int i = 0; i < ggml_graph_n_nodes(g.gf); ++i) {
        if (!ggml_backend_dev_supports_op(dev, ggml_graph_node(g.gf, i))) {
            fprintf(stderr, "  %s: node %d not supported\n", ggml_backend_name(be), i);
            return false;
        }
    }
    ggml_backend_buffer_clear(g.buf, 0);
    for (const gin & i : in) {
        ggml_backend_tensor_set(i.t, i.data, 0, i.size);
    }
    ggml_backend_graph_compute(be, g.gf);
    res.assign(out.size(), {});
    for (size_t k = 0; k < out.size(); ++k) {
        res[k].resize(ggml_nelements(out[k]));
        ggml_backend_tensor_get(out[k], res[k].data(), 0, res[k].size()*sizeof(float));
    }
    return true;
}

ggml_cuda_lsa_sel_opts opts(int fast, int wide, int once, int pre, int z10 = -1, int pre_min = -1) {
    return ggml_cuda_lsa_sel_opts{ fast, wide, once, pre, pre_min, z10, 0.0f, 0 };
}

// positions with holes, first-cell copy per B-cell block
std::vector<float> block_positions(int64_t nbs, int64_t B) {
    std::vector<float> p(nbs);
    for (int64_t b = 0; b < nbs; ++b) {
        const int64_t i = b*B;
        p[b] = (float) (i + 37*(i/1000));
    }
    return p;
}

// random Q8_0 rows: small positive scales, uniform int8
std::vector<uint8_t> q8_rows(std::mt19937 & rng, int64_t d, int64_t n) {
    std::vector<uint8_t> v(ggml_row_size(GGML_TYPE_Q8_0, d)*n);
    std::uniform_int_distribution<int> u8(-127, 127);
    std::uniform_real_distribution<float> sc(0.004f, 0.012f);
    const size_t bs = 2 + 32;
    for (size_t o = 0; o + bs <= v.size(); o += bs) {
        const ggml_fp16_t h = ggml_fp32_to_fp16(sc(rng));
        memcpy(&v[o], &h, 2);
        for (int i = 0; i < 32; ++i) {
            v[o + 2 + i] = (uint8_t) (int8_t) u8(rng);
        }
    }
    return v;
}

// GPU picks == CPU picks up to near ties at the cutoff (score = ref): equal counts per row, no GPU-only pick below the worst
// CPU pick and no CPU-only pick below the worst GPU pick (a missed winner), the pages picked by one side only all within
// rounding of each other, and (cand non-null) every GPU pick a stage-1 candidate (cand: CPU select of the candidates)
int64_t near_tie_bad(const std::vector<float> & cpu, const std::vector<float> & gpu, const std::vector<float> & ref, int64_t n,
        int64_t T, bool shared_sum, const std::vector<float> * cand = nullptr) {
    int64_t bad = 0;
    auto score = [&](int64_t t, int64_t b) {
        if (!shared_sum) {
            return ref[t*n + b];
        }
        float s = 0.0f;
        for (int64_t r = 0; r < T; ++r) {
            s += ref[r*n + b];
        }
        return s;
    };
    auto tol = [](float x) { return 1e-3f*std::max(1.0f, std::fabs(x)); };
    for (int64_t t = 0; t < T; ++t) {
        float mn_c = INFINITY, mn_g = INFINITY, lo = INFINITY, hi = -INFINITY;
        int64_t nc = 0, ng = 0;
        for (int64_t b = 0; b < n; ++b) {
            const bool c = cpu[t*n + b] > 0.5f, g = gpu[t*n + b] > 0.5f;
            nc += c;
            ng += g;
            mn_c = c ? std::min(mn_c, score(t, b)) : mn_c;
            mn_g = g ? std::min(mn_g, score(t, b)) : mn_g;
            if (c != g) {
                lo = std::min(lo, score(t, b));
                hi = std::max(hi, score(t, b));
            }
            bad += g && cand && (*cand)[t*n + b] < 0.5f;
        }
        bad += nc != ng;
        for (int64_t b = 0; b < n; ++b) {
            const bool c = cpu[t*n + b] > 0.5f, g = gpu[t*n + b] > 0.5f;
            bad += g && !c && score(t, b) < mn_c - tol(mn_c);
            bad += c && !g && score(t, b) < mn_g - tol(mn_g);
        }
        bad += hi > lo && hi - lo > tol(hi);
    }
    return bad;
}

} // namespace

// -------------------------------------------------------------------------------------------------------------------
// select-variant parity

int lsa_sel_parity_cuda(ggml_backend_t cpu, ggml_backend_t gpu) {
    if (!gpu || strncmp(ggml_backend_name(gpu), "CUDA", 4) != 0) {
        return 0;
    }
    ggml_backend_cuda_context * cctx = (ggml_backend_cuda_context *) gpu->context;
    int fail = 0;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    struct arm_t { const char * name; ggml_cuda_lsa_sel_opts o; };
    const arm_t arms[] = {
        { "legacy",      opts(0, 0, 0, 0) },     { "fast",        opts(1, 0, 0, 0) },
        { "wide",        opts(0, 1, 0, 0) },     { "fast+wide",   opts(1, 1, 0, 0) },
        { "shared-once", opts(1, 1, 1, 0) },     { "prefilter",   opts(1, 1, 0, 2) },
        { "prefilter z0 (fallback)", opts(1, 1, 0, 2, 0) }, { "prefilter legacy hist", opts(0, 0, 0, 2) },
    };
    enum { GAUSS, SPIKE, RAMP, TIES, STEPS, N_DIST };
    static const char * dname[N_DIST] = { "gaussian", "spiked", "ramp", "all-ties", "steps" };
    uint32_t fb_z0 = 0, fb_def = 0;
    int64_t runs = 0;
    cudaStream_t st = cctx->stream();
    (void) ggml_cuda_lsa_prethresh_fallbacks(st);
    for (int64_t nbs : { 784, 2048, 8192, 6272, 16384, 65536 }) {
        const int64_t B = nbs == 6272 || nbs == 16384 || nbs == 65536 ? 16 : 128;
        const int64_t n_kv = nbs*B;
        const int64_t keep = (int64_t) (0.195*n_kv);
        const int64_t ku = std::max<int64_t>(1, std::min<int64_t>(nbs, keep/B));
        const int64_t kc = std::min<int64_t>(nbs, (int64_t) std::ceil(2.0*keep/B));
        const std::vector<float> cpb = block_positions(nbs, B);
        std::vector<float> cpf;
        if (nbs <= 8192) {
            cpf.assign(n_kv, 0.0f);
            for (int64_t i = 0; i < n_kv; ++i) {
                cpf[i] = (float) (i + 37*(i/1000));
            }
        }
        for (int64_t T : { 1, 4 }) {
            for (int shared : { 0, 1, 2 }) {
                if (T == 1 && shared) {
                    continue;
                }
                for (int dist = 0; dist < N_DIST; ++dist) {
                    for (int64_t kb : { ku, kc }) {
                        if (kb == kc && dist != GAUSS) {
                            continue;
                        }
                        std::vector<float> S(nbs*T), qp(T);
                        for (int64_t t = 0; t < T; ++t) {
                            qp[t] = cpb[nbs - 1] + (float) B + (float) (t - T + 1);
                            for (int64_t b = 0; b < nbs; ++b) {
                                float v = 0.0f;
                                switch (dist) {
                                    case GAUSS: v = nd(rng); break;
                                    case SPIKE: v = (rng() % 97 == 0) ? 20.0f + nd(rng) : -5.0f + 0.01f*nd(rng); break;
                                    case RAMP:  v = 1e-3f*(float) b + (t ? 0.5f*(float) t : 0.0f); break;
                                    case TIES:  v = 0.0f; break;
                                    case STEPS: v = std::round(2.0f*nd(rng))*0.5f; break;
                                }
                                S[t*nbs + b] = v;
                            }
                        }
                        const bool full = !cpf.empty() && (dist & 1);
                        const std::vector<float> & pos = full ? cpf : cpb;
                        const int window = (int) (40*B + B/3), sinks = (int) (2*B);
                        std::vector<float> ref;
                        for (int a = -1; a < (int) (sizeof(arms)/sizeof(arms[0])); ++a) {
                            gctx g;
                            ggml_tensor * ts   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, nbs, T);
                            ggml_tensor * cpos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, (int64_t) pos.size());
                            ggml_tensor * qpos = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1, T);
                            ggml_tensor * sel  = ggml_lsa_block_select(g.ctx, ts, cpos, qpos, (int) B, window, sinks, (int) kb, shared);
                            if (a >= 0) {
                                ggml_cuda_lsa_sel_set_test_opts(&arms[a].o);
                            }
                            std::vector<std::vector<float>> res;
                            const bool ok = run_graph(a < 0 ? cpu : gpu, g, { { ts, S.data(), S.size()*4 }, { cpos, pos.data(), pos.size()*4 },
                                    { qpos, qp.data(), qp.size()*4 } }, { sel }, res);
                            ggml_cuda_lsa_sel_set_test_opts(nullptr);
                            if (!ok) {
                                ++fail;
                                continue;
                            }
                            if (a < 0) {
                                ref = res[0];
                                continue;
                            }
                            ++runs;
                            const uint32_t fb = ggml_cuda_lsa_prethresh_fallbacks(st);
                            (a == 6 ? fb_z0 : fb_def) += fb;
                            if (res[0] != ref) {
                                ++fail;
                                fprintf(stderr, "FAIL select %s != CPU: units %lld B %lld T %lld shared %d %s kb %lld %s positions\n",
                                        arms[a].name, (long long) nbs, (long long) B, (long long) T, shared, dname[dist], (long long) kb,
                                        full ? "per-cell" : "compact");
                            }
                        }
                    }
                }
            }
        }
    }
    printf("  select variants: %lld GPU runs vs CPU, prefilter fallbacks %u (z 4.5), %u (z 0, forced fallback)\n", (long long) runs,
            fb_def, fb_z0);
    if (fb_z0 == 0) {
        ++fail;
        fprintf(stderr, "FAIL prefilter fallback never taken at z 0\n");
    }

    // one block select on a backend (a >= 0: GPU with the given selector switches), result in res
    auto select_on = [&](ggml_backend_t be, const ggml_cuda_lsa_sel_opts * o, int64_t nbs, int64_t B, int64_t T, int shared,
            int64_t kb, int window, int sinks, const std::vector<float> & S, const std::vector<float> & pos,
            const std::vector<float> & qp, std::vector<float> & res) {
        gctx g;
        ggml_tensor * ts   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, nbs, T);
        ggml_tensor * cpos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, (int64_t) pos.size());
        ggml_tensor * qpos = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1, T);
        ggml_tensor * sel  = ggml_lsa_block_select(g.ctx, ts, cpos, qpos, (int) B, window, sinks, (int) kb, shared);
        if (o) {
            ggml_cuda_lsa_sel_set_test_opts(o);
        }
        std::vector<std::vector<float>> r;
        const bool ok = run_graph(be, g, { { ts, S.data(), S.size()*4 }, { cpos, pos.data(), pos.size()*4 }, { qpos, qp.data(), qp.size()*4 } },
                { sel }, r);
        ggml_cuda_lsa_sel_set_test_opts(nullptr);
        if (ok) {
            res = r[0];
        }
        return ok;
    };

    // keys in shared memory up to LSA_SEL_MAX_NBS (11776) units, in global scratch above: ordinary, shared-once and prefilter
    // selects (prefilter minimum 11777 and 12289) and the x2 rerank (stage 1 selects over every page) around the bound
    {
        const int64_t B = 16, d = 64, PB = 128, nmax = 12289;
        const ggml_cuda_lsa_sel_opts o_leg = opts(0, 0, 0, 0), o_fw = opts(1, 1, 0, 0), o_once = opts(1, 1, 1, 0),
            o_lo = opts(1, 1, 0, 1, -1, 11777), o_hi = opts(1, 1, 0, 1, -1, 12289);
        struct bnd_t { const char * name; const ggml_cuda_lsa_sel_opts * o; };
        const bnd_t bnd[] = { { "legacy", &o_leg }, { "fast+wide", &o_fw }, { "shared-once", &o_once }, { "prefilter min 11777", &o_lo },
            { "prefilter min 12289", &o_hi } };
        const int64_t nw = GGML_LSA_SUB8_N*GGML_LSA_SUB8_W;
        const std::vector<uint8_t> idx = q8_rows(rng, d, nmax*PB);
        std::vector<uint32_t> ps(nw*nmax);
        for (auto & w : ps) {
            w = (uint32_t) rng();
        }
        int64_t nb_runs = 0;
        for (int64_t nbs : { 11776, 11968, 12000, 12288, 12289 }) {
            const std::vector<float> cpb = block_positions(nbs, B);
            const int64_t kb = (int64_t) (0.195*nbs);
            const int window = (int) (40*B + B/3), sinks = (int) (2*B);
            for (int64_t T : { 1, 4 }) {
                for (int shared : { 0, 1 }) {
                    if (T == 1 && shared) {
                        continue;
                    }
                    std::vector<float> S(nbs*T), qp(T), ref, got;
                    for (int64_t t = 0; t < T; ++t) {
                        qp[t] = cpb[nbs - 1] + (float) B + (float) (t - T + 1);
                    }
                    for (auto & v : S) {
                        v = nd(rng);
                    }
                    if (!select_on(cpu, nullptr, nbs, B, T, shared, kb, window, sinks, S, cpb, qp, ref)) {
                        ++fail;
                        continue;
                    }
                    for (const bnd_t & a : bnd) {
                        ++nb_runs;
                        if (!select_on(gpu, a.o, nbs, B, T, shared, kb, window, sinks, S, cpb, qp, got) || got != ref) {
                            ++fail;
                            fprintf(stderr, "FAIL select %s != CPU at the shared-memory bound: units %lld T %lld shared %d\n", a.name,
                                    (long long) nbs, (long long) T, shared);
                        }
                    }
                }
                // sub-page x2 rerank over nbs 128-cell pages
                const int shared = T > 1 ? 1 : 0;
                const int64_t ku = std::max<int64_t>(1, (int64_t) (0.195*nbs));
                const std::vector<float> cpp = block_positions(nbs, PB);
                std::vector<float> q(d*T), qp(T);
                for (auto & v : q) {
                    v = 3.0f*nd(rng);
                }
                for (int64_t t = 0; t < T; ++t) {
                    qp[t] = cpp[nbs - 1] + (float) PB + (float) (t - T + 1);
                }
                std::vector<std::vector<float>> ref;
                for (int a = -1; a < 2; ++a) {
                    gctx g;
                    ggml_tensor * tq   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, d, T);
                    ggml_tensor * tps  = ggml_lsa_sub8_new(g.ctx, nbs, 1);
                    ggml_tensor * cpos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, nbs);
                    ggml_tensor * qpos = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1, T);
                    ggml_tensor * tidx = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q8_0, d, nbs*PB);
                    std::vector<ggml_tensor *> out = { ggml_lsa_sub8_rerank(g.ctx, tq, tps, tidx, cpos, qpos, nullptr, nbs, 2.0f, 4096, 256,
                            (int) ku, shared, 2) };
                    if (a < 0) {
                        out.push_back(ggml_lsa_unit_lse(g.ctx, tidx, tq, nullptr, (int) PB, 2.0f));
                        out.push_back(ggml_lsa_sub8_select(g.ctx, tq, tps, cpos, qpos, nbs, 2.0f, 4096, 256, (int) (2*ku), shared));
                    }
                    const ggml_cuda_lsa_sel_opts o = a == 1 ? o_lo : o_once;
                    if (a >= 0) {
                        ggml_cuda_lsa_sel_set_test_opts(&o);
                    }
                    std::vector<std::vector<float>> res;
                    const bool ok = run_graph(a < 0 ? cpu : gpu, g, { { tq, q.data(), q.size()*4 }, { tps, ps.data(), (size_t) (nw*nbs)*4 },
                            { cpos, cpp.data(), cpp.size()*4 }, { qpos, qp.data(), qp.size()*4 },
                            { tidx, idx.data(), (size_t) (nbs*PB)*ggml_row_size(GGML_TYPE_Q8_0, d) } }, out, res);
                    ggml_cuda_lsa_sel_set_test_opts(nullptr);
                    if (!ok) {
                        ++fail;
                        break;
                    }
                    if (a < 0) {
                        ref = res;
                        continue;
                    }
                    ++nb_runs;
                    if (near_tie_bad(ref[0], res[0], ref[1], nbs, T, shared == 1, &ref[2]) != 0) {
                        ++fail;
                        fprintf(stderr, "FAIL sub-page rerank (%s) != CPU at the shared-memory bound: pages %lld T %lld\n",
                                a ? "prefilter min 11777" : "shared-once", (long long) nbs, (long long) T);
                    }
                }
            }
        }
        printf("  shared-memory key bound (11776..12289 units): %lld GPU runs vs CPU\n", (long long) nb_runs);
    }

    // GGML_LSA_SEL_PRETHRESH_Z validation (finite and >= 0, at most 100, else 4.5) and a raw out-of-range z clamped by the
    // sampling kernel: the prefilter still picks what the CPU op picks
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float zin[] = { -20.0f, nan, INFINITY, 250.0f, 3.0f, 0.0f }, zout[] = { 4.5f, 4.5f, 4.5f, 100.0f, 3.0f, 0.0f };
        for (size_t i = 0; i < sizeof(zin)/sizeof(zin[0]); ++i) {
            const float v = ggml_cuda_lsa_sel_prethresh_z_valid(zin[i]);
            if (v != zout[i]) {
                ++fail;
                fprintf(stderr, "FAIL prefilter z %g validated to %g, want %g\n", zin[i], v, zout[i]);
            }
        }
        const int64_t nbs = 8192, B = 128, kb = (int64_t) (0.195*nbs);
        const std::vector<float> cpb = block_positions(nbs, B);
        for (int64_t T : { 1, 4 }) {
            const int shared = T > 1 ? 1 : 0;
            std::vector<float> S(nbs*T), qp(T), ref, got;
            for (int64_t t = 0; t < T; ++t) {
                qp[t] = cpb[nbs - 1] + (float) B + (float) (t - T + 1);
            }
            for (auto & v : S) {
                v = nd(rng);
            }
            if (!select_on(cpu, nullptr, nbs, B, T, shared, kb, 4096, 256, S, cpb, qp, ref)) {
                ++fail;
                continue;
            }
            for (float z : { -20.0f, nan }) {
                for (int set : { 1, 2 }) {
                    ggml_cuda_lsa_sel_opts o = opts(1, 1, 0, 2);
                    o.prethresh_z     = z;
                    o.prethresh_z_set = set;
                    if (!select_on(gpu, &o, nbs, B, T, shared, kb, 4096, 256, S, cpb, qp, got) || got != ref) {
                        ++fail;
                        fprintf(stderr, "FAIL prefilter select with z %g (%s) != CPU (T %lld)\n", z, set == 1 ? "validated" : "raw",
                                (long long) T);
                    }
                }
            }
        }
    }

    // one writer node per format captured in a CUDA graph and replayed with changing seal ids (-1 = no write) and new index
    // rows: after every replay the whole summary buffer equals the CPU reconstruction (listed pages rebuilt, the rest kept)
    {
        const int64_t d = 64, B = 128, np = 16, n_kv = np*B;
        const size_t rs = ggml_row_size(GGML_TYPE_Q8_0, d);
        const int32_t seq[5][4] = { { -1, -1, -1, -1 }, { 7, 7, 7, 7 }, { 8, 8, -1, -1 }, { -1, -1, -1, -1 }, { 7, 7, -1, -1 } };
        for (int fmt : { 0, (int) GGML_LSA_SUB8_N, (int) GGML_LSA_PAGE_FMT_BOX4, (int) GGML_LSA_PAGE_FMT_HYB }) {
            const int nw = fmt ? ggml_lsa_sub_words(fmt) : ggml_lsa_page_words(d, 4);
            const char * name = fmt ? ggml_lsa_page_fmt_name(fmt) : "32B";
            auto build = [&](const std::vector<uint8_t> & rows, int64_t p, uint32_t * out) {
                if (fmt) {
                    ggml_lsa_sub_build_ref(rows.data(), rs, GGML_TYPE_Q8_0, p, fmt, out);
                } else {
                    ggml_lsa_page_build_ref(rows.data(), rs, GGML_TYPE_Q8_0, d, B, p, 4, out);
                }
            };
            gctx g;
            ggml_tensor * idx = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q8_0, d, n_kv);
            ggml_tensor * ids = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, 4);
            ggml_tensor * ps  = fmt ? ggml_lsa_sub_new(g.ctx, fmt, np, 1) : ggml_lsa_page_new(g.ctx, d, 4, np, 1);
            ggml_tensor * wr  = fmt ? ggml_lsa_sub_write(g.ctx, ps, idx, ids, 0, fmt) : ggml_lsa_page_write(g.ctx, ps, idx, ids, 0, (int) B, 4);
            ggml_build_forward_expand(g.gf, wr);
            g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, gpu);
            std::vector<uint8_t> rows = q8_rows(rng, d, n_kv);
            std::vector<uint32_t> mirror((size_t) nw*np), got(mirror.size());
            for (int64_t p = 0; p < np; ++p) {
                build(rows, p, mirror.data() + p*nw);
            }
            ggml_backend_tensor_set(idx, rows.data(), 0, rows.size());
            ggml_backend_tensor_set(ps, mirror.data(), 0, mirror.size()*4);
            ggml_backend_tensor_set(ids, seq[0], 0, sizeof(seq[0]));
            ggml_cuda_lsa_block_select(*cctx, wr); // pool sized before the capture (all -1: nothing written)
            CK(cudaStreamSynchronize(st));
            cudaGraph_t cg;
            cudaGraphExec_t ce;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            ggml_cuda_lsa_block_select(*cctx, wr);
            CK(cudaStreamEndCapture(st, &cg));
            CK(cudaGraphInstantiate(&ce, cg, nullptr, nullptr, 0));
            for (int k = 0; k < 5; ++k) {
                rows = q8_rows(rng, d, n_kv);
                ggml_backend_tensor_set(idx, rows.data(), 0, rows.size());
                ggml_backend_tensor_set(ids, seq[k], 0, sizeof(seq[k]));
                CK(cudaGraphLaunch(ce, st));
                CK(cudaStreamSynchronize(st));
                for (int i = 0; i < 4; ++i) {
                    if (seq[k][i] >= 0) {
                        build(rows, seq[k][i], mirror.data() + seq[k][i]*nw);
                    }
                }
                ggml_backend_tensor_get(ps, got.data(), 0, got.size()*4);
                if (got != mirror) {
                    int64_t p = 0;
                    while (p < np && std::equal(got.begin() + p*nw, got.begin() + (p + 1)*nw, mirror.begin() + p*nw)) {
                        ++p;
                    }
                    ++fail;
                    fprintf(stderr, "FAIL %s writer replayed from a CUDA graph != CPU after ids [%d,%d,%d,%d]: first bad page %lld\n", name,
                            seq[k][0], seq[k][1], seq[k][2], seq[k][3], (long long) p);
                }
            }
            CK(cudaGraphExecDestroy(ce));
            CK(cudaGraphDestroy(cg));
        }
    }

    // fused sub-page prefilter (scores computed inside the prefilter) and the rerank with a prefiltered stage 1
    {
        const int64_t d = 64, B = 128, nw = GGML_LSA_SUB8_N*GGML_LSA_SUB8_W;
        for (int64_t np : { 2048, 8192 }) {
            const int64_t n_kv = np*B;
            std::vector<uint32_t> ps(nw*np);
            for (int64_t p = 0; p < np; ++p) { // a slow topic drift plus noise in the 4-bit codes
                for (int64_t w = 0; w < nw; ++w) {
                    uint32_t v = 0;
                    for (int k = 0; k < 8; ++k) {
                        const float x = 7.5f + 3.0f*std::sin(0.002f*(float) p + 0.7f*(float) (w*8 + k)) + 1.5f*nd(rng);
                        v |= (uint32_t) std::min(15, std::max(0, (int) std::lround(x))) << (4*k);
                    }
                    ps[p*nw + w] = v;
                }
            }
            const std::vector<uint8_t> idx = np <= 2048 ? q8_rows(rng, d, n_kv) : std::vector<uint8_t>();
            const std::vector<float> cpb = block_positions(np, B);
            for (int64_t T : { 1, 4 }) {
                for (int shared : { 0, 1 }) {
                    if (T == 1 && shared) {
                        continue;
                    }
                    const int64_t keep = (int64_t) (0.195*n_kv);
                    const int64_t ku = std::max<int64_t>(1, std::min<int64_t>(np, keep/B));
                    std::vector<float> q(d*T), qp(T);
                    for (auto & v : q) {
                        v = 3.0f*nd(rng);
                    }
                    for (int64_t t = 0; t < T; ++t) {
                        qp[t] = cpb[np - 1] + (float) B + (float) (t - T + 1);
                    }
                    for (int rr = 0; rr < (idx.empty() ? 1 : 2); ++rr) {
                        std::vector<std::vector<float>> ref;
                        for (int a = -1; a < 2; ++a) {
                            gctx g;
                            ggml_tensor * tq   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, d, T);
                            ggml_tensor * tps  = ggml_lsa_sub8_new(g.ctx, np, 1);
                            ggml_tensor * cpos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, np);
                            ggml_tensor * qpos = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1, T);
                            ggml_tensor * tidx = rr ? ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q8_0, d, n_kv) : nullptr;
                            ggml_tensor * sel  = rr ? ggml_lsa_sub8_rerank(g.ctx, tq, tps, tidx, cpos, qpos, nullptr, np, 2.0f, 4096, 256,
                                    (int) ku, shared, 2) : ggml_lsa_sub8_select(g.ctx, tq, tps, cpos, qpos, np, 2.0f, 4096, 256, (int) ku, shared);
                            std::vector<ggml_tensor *> out = { sel };
                            if (a < 0 && rr) {
                                out.push_back(ggml_lsa_unit_lse(g.ctx, tidx, tq, nullptr, (int) B, 2.0f));
                                out.push_back(ggml_lsa_sub8_select(g.ctx, tq, tps, cpos, qpos, np, 2.0f, 4096, 256, (int) (2*ku), shared));
                            }
                            std::vector<gin> in = { { tq, q.data(), q.size()*4 }, { tps, ps.data(), ps.size()*4 },
                                { cpos, cpb.data(), cpb.size()*4 }, { qpos, qp.data(), qp.size()*4 } };
                            if (rr) {
                                in.push_back({ tidx, idx.data(), idx.size() });
                            }
                            const ggml_cuda_lsa_sel_opts o = opts(1, 1, 1, a == 1 ? 2 : 0);
                            if (a >= 0) {
                                ggml_cuda_lsa_sel_set_test_opts(&o);
                            }
                            std::vector<std::vector<float>> res;
                            const bool ok = run_graph(a < 0 ? cpu : gpu, g, in, out, res);
                            ggml_cuda_lsa_sel_set_test_opts(nullptr);
                            if (!ok) {
                                ++fail;
                                continue;
                            }
                            if (a < 0) {
                                ref = res;
                                continue;
                            }
                            const bool same = rr ? near_tie_bad(ref[0], res[0], ref[1], np, T, shared == 1 && T > 1, &ref[2]) == 0 : res[0] == ref[0];
                            if (!same) {
                                ++fail;
                                fprintf(stderr, "FAIL sub-page %s (%s) != CPU: pages %lld T %lld shared %d\n", rr ? "rerank" : "select",
                                        a ? "prefilter" : "direct", (long long) np, (long long) T, shared);
                            }
                        }
                    }
                }
            }
        }
    }

    // dual-box 272 B and hybrid 528 B summaries (z-max scores): direct and prefilter select, x2 rerank, against the CPU op
    {
        const int64_t d = 64, B = 128;
        for (int64_t np : { 2048, 8192, 9001 }) {
            const int64_t n_kv = np*B;
            const std::vector<uint8_t> idx = q8_rows(rng, d, n_kv);
            const std::vector<float> cpb = block_positions(np, B);
            for (int fmt : { (int) GGML_LSA_PAGE_FMT_BOX4, (int) GGML_LSA_PAGE_FMT_HYB }) {
                const int64_t nw = ggml_lsa_sub_words(fmt);
                std::vector<uint32_t> ps(nw*np);
                for (int64_t p = 0; p < np; ++p) {
                    ggml_lsa_sub_build_ref(idx.data(), ggml_row_size(GGML_TYPE_Q8_0, d), GGML_TYPE_Q8_0, p, fmt, ps.data() + p*nw);
                }
                for (int64_t T : { 1, 4 }) {
                    for (int shared : { 0, 1, 2 }) {
                        if (T == 1 && shared) {
                            continue;
                        }
                        const int64_t ku = std::max<int64_t>(1, std::min<int64_t>(np, (int64_t) (0.195*n_kv)/B));
                        std::vector<float> q(d*T), qp(T);
                        for (auto & v : q) {
                            v = 3.0f*nd(rng);
                        }
                        for (int64_t t = 0; t < T; ++t) {
                            qp[t] = cpb[np - 1] + (float) B + (float) (t - T + 1);
                        }
                        for (int rr = 0; rr < (np <= 2048 && shared != 2 ? 2 : 1); ++rr) {
                            std::vector<std::vector<float>> ref;
                            for (int a = -1; a < 2; ++a) {
                                gctx g;
                                ggml_tensor * tq   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, d, T);
                                ggml_tensor * tps  = ggml_lsa_sub_new(g.ctx, fmt, np, 1);
                                ggml_tensor * cpos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, np);
                                ggml_tensor * qpos = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1, T);
                                ggml_tensor * tidx = rr ? ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q8_0, d, n_kv) : nullptr;
                                ggml_tensor * sel  = rr ? ggml_lsa_sub_rerank(g.ctx, tq, tps, tidx, cpos, qpos, nullptr, np, 2.0f, 4096, 256,
                                        (int) ku, shared, 2, fmt) :
                                        ggml_lsa_sub_select(g.ctx, tq, tps, cpos, qpos, np, 2.0f, 4096, 256, (int) ku, shared, fmt);
                                std::vector<ggml_tensor *> out = { sel };
                                if (a < 0 && rr) {
                                    out.push_back(ggml_lsa_unit_lse(g.ctx, tidx, tq, nullptr, (int) B, 2.0f));
                                    out.push_back(ggml_lsa_sub_select(g.ctx, tq, tps, cpos, qpos, np, 2.0f, 4096, 256, (int) (2*ku), shared, fmt));
                                }
                                std::vector<gin> in = { { tq, q.data(), q.size()*4 }, { tps, ps.data(), ps.size()*4 },
                                    { cpos, cpb.data(), cpb.size()*4 }, { qpos, qp.data(), qp.size()*4 } };
                                if (rr) {
                                    in.push_back({ tidx, idx.data(), idx.size() });
                                }
                                const ggml_cuda_lsa_sel_opts o = opts(1, 1, 1, a == 1 ? 2 : 0);
                                if (a >= 0) {
                                    ggml_cuda_lsa_sel_set_test_opts(&o);
                                }
                                std::vector<std::vector<float>> res;
                                const bool ok = run_graph(a < 0 ? cpu : gpu, g, in, out, res);
                                ggml_cuda_lsa_sel_set_test_opts(nullptr);
                                if (!ok) {
                                    ++fail;
                                    continue;
                                }
                                if (a < 0) {
                                    ref = res;
                                    continue;
                                }
                                const bool same = rr ? near_tie_bad(ref[0], res[0], ref[1], np, T, shared == 1 && T > 1, &ref[2]) == 0 : res[0] == ref[0];
                                if (!same) {
                                    ++fail;
                                    fprintf(stderr, "FAIL %s %s (%s) != CPU: pages %lld T %lld shared %d\n", ggml_lsa_page_fmt_name(fmt),
                                            rr ? "rerank" : "select", a ? "prefilter" : "direct", (long long) np, (long long) T, shared);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // a dual-box / hybrid select (score, z-max, prefilter select) captured in a CUDA graph and replayed on new queries
    {
        const int64_t d = 64, B = 128, np = 8192, n_kv = np*B, ku = (int64_t) (0.195*np);
        const std::vector<uint8_t> idx = q8_rows(rng, d, n_kv);
        const std::vector<float> cpb = block_positions(np, B);
        for (int fmt : { (int) GGML_LSA_PAGE_FMT_BOX4, (int) GGML_LSA_PAGE_FMT_HYB }) {
            const int64_t nw = ggml_lsa_sub_words(fmt);
            std::vector<uint32_t> ps(nw*np);
            for (int64_t p = 0; p < np; ++p) {
                ggml_lsa_sub_build_ref(idx.data(), ggml_row_size(GGML_TYPE_Q8_0, d), GGML_TYPE_Q8_0, p, fmt, ps.data() + p*nw);
            }
            for (int64_t T : { 1, 4 }) {
                const int shared = T > 1 ? 1 : 0;
                std::vector<float> qp(T), q(d*T);
                for (int64_t t = 0; t < T; ++t) {
                    qp[t] = cpb[np - 1] + (float) B + (float) (t - T + 1);
                }
                gctx g;
                ggml_tensor * tq   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, d, T);
                ggml_tensor * tps  = ggml_lsa_sub_new(g.ctx, fmt, np, 1);
                ggml_tensor * cpos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, np);
                ggml_tensor * qpos = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1, T);
                ggml_tensor * sel  = ggml_lsa_sub_select(g.ctx, tq, tps, cpos, qpos, np, 2.0f, 4096, 256, (int) ku, shared, fmt);
                ggml_build_forward_expand(g.gf, sel);
                g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, gpu);
                ggml_backend_tensor_set(tps, ps.data(), 0, ps.size()*4);
                ggml_backend_tensor_set(cpos, cpb.data(), 0, cpb.size()*4);
                ggml_backend_tensor_set(qpos, qp.data(), 0, qp.size()*4);
                for (auto & v : q) {
                    v = nd(rng);
                }
                ggml_backend_tensor_set(tq, q.data(), 0, q.size()*4);
                const ggml_cuda_lsa_sel_opts o = opts(1, 1, 0, 2);
                ggml_cuda_lsa_sel_set_test_opts(&o);
                ggml_cuda_lsa_block_select(*cctx, sel); // pool sized before the capture
                CK(cudaStreamSynchronize(st));
                cudaGraph_t cg;
                cudaGraphExec_t ce;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
                ggml_cuda_lsa_block_select(*cctx, sel);
                CK(cudaStreamEndCapture(st, &cg));
                CK(cudaGraphInstantiate(&ce, cg, nullptr, nullptr, 0));
                ggml_cuda_lsa_sel_set_test_opts(nullptr);
                for (int rep = 0; rep < 3; ++rep) {
                    for (auto & v : q) {
                        v = 3.0f*nd(rng);
                    }
                    ggml_backend_tensor_set(tq, q.data(), 0, q.size()*4);
                    CK(cudaGraphLaunch(ce, st));
                    CK(cudaStreamSynchronize(st));
                    std::vector<float> got(np*T);
                    ggml_backend_tensor_get(sel, got.data(), 0, got.size()*4);
                    gctx gc;
                    ggml_tensor * tq2  = ggml_new_tensor_2d(gc.ctx, GGML_TYPE_F32, d, T);
                    ggml_tensor * tps2 = ggml_lsa_sub_new(gc.ctx, fmt, np, 1);
                    ggml_tensor * cp2  = ggml_new_tensor_1d(gc.ctx, GGML_TYPE_F32, np);
                    ggml_tensor * qp2  = ggml_new_tensor_2d(gc.ctx, GGML_TYPE_F32, 1, T);
                    ggml_tensor * s2   = ggml_lsa_sub_select(gc.ctx, tq2, tps2, cp2, qp2, np, 2.0f, 4096, 256, (int) ku, shared, fmt);
                    std::vector<std::vector<float>> res;
                    if (!run_graph(cpu, gc, { { tq2, q.data(), q.size()*4 }, { tps2, ps.data(), ps.size()*4 }, { cp2, cpb.data(), cpb.size()*4 },
                            { qp2, qp.data(), qp.size()*4 } }, { s2 }, res) || res[0] != got) {
                        ++fail;
                        fprintf(stderr, "FAIL %s select replayed from a CUDA graph != CPU (T %lld replay %d)\n", ggml_lsa_page_fmt_name(fmt),
                                (long long) T, rep);
                    }
                }
                CK(cudaGraphExecDestroy(ce));
                CK(cudaGraphDestroy(cg));
            }
        }
    }

    // a prefilter select captured in a CUDA graph and replayed on new scores (counters reset inside the graph)
    {
        const int64_t nbs = 8192, B = 128, T = 1, kb = (int64_t) (0.195*nbs);
        gctx g;
        ggml_tensor * ts   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, nbs, T);
        ggml_tensor * cpos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, nbs);
        ggml_tensor * qpos = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1, T);
        ggml_tensor * sel  = ggml_lsa_block_select(g.ctx, ts, cpos, qpos, (int) B, 4096, 256, (int) kb, 0);
        ggml_build_forward_expand(g.gf, sel);
        g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, gpu);
        const std::vector<float> cpb = block_positions(nbs, B);
        const float qp = cpb[nbs - 1] + (float) B;
        ggml_backend_tensor_set(cpos, cpb.data(), 0, cpb.size()*4);
        ggml_backend_tensor_set(qpos, &qp, 0, 4);
        const ggml_cuda_lsa_sel_opts o = opts(1, 1, 0, 2);
        ggml_cuda_lsa_sel_set_test_opts(&o);
        std::vector<float> S(nbs);
        for (auto & v : S) {
            v = nd(rng);
        }
        ggml_backend_tensor_set(ts, S.data(), 0, S.size()*4);
        ggml_cuda_lsa_block_select(*cctx, sel); // pool sized before the capture
        CK(cudaStreamSynchronize(st));
        cudaGraph_t cg;
        cudaGraphExec_t ce;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        ggml_cuda_lsa_block_select(*cctx, sel);
        CK(cudaStreamEndCapture(st, &cg));
        CK(cudaGraphInstantiate(&ce, cg, nullptr, nullptr, 0));
        ggml_cuda_lsa_sel_set_test_opts(nullptr);
        for (int rep = 0; rep < 3; ++rep) {
            for (auto & v : S) {
                v = rep == 2 ? std::round(nd(rng)) : nd(rng);
            }
            ggml_backend_tensor_set(ts, S.data(), 0, S.size()*4);
            CK(cudaGraphLaunch(ce, st));
            CK(cudaStreamSynchronize(st));
            std::vector<float> got(nbs);
            ggml_backend_tensor_get(sel, got.data(), 0, got.size()*4);
            gctx gc;
            ggml_tensor * ts2 = ggml_new_tensor_2d(gc.ctx, GGML_TYPE_F32, nbs, T);
            ggml_tensor * cp2 = ggml_new_tensor_1d(gc.ctx, GGML_TYPE_F32, nbs);
            ggml_tensor * qp2 = ggml_new_tensor_2d(gc.ctx, GGML_TYPE_F32, 1, T);
            ggml_tensor * s2  = ggml_lsa_block_select(gc.ctx, ts2, cp2, qp2, (int) B, 4096, 256, (int) kb, 0);
            std::vector<std::vector<float>> res;
            if (!run_graph(cpu, gc, { { ts2, S.data(), S.size()*4 }, { cp2, cpb.data(), cpb.size()*4 }, { qp2, &qp, 4 } }, { s2 }, res) ||
                    res[0] != got) {
                ++fail;
                fprintf(stderr, "FAIL prefilter select replayed from a CUDA graph != CPU (replay %d)\n", rep);
            }
        }
        CK(cudaGraphExecDestroy(ce));
        CK(cudaGraphDestroy(cg));
    }
    return fail;
}

// -------------------------------------------------------------------------------------------------------------------
// bench

namespace {

struct bench_opts {
    int iters = 50, warmup = 10;
    std::vector<int64_t> nkv = { 100352, 250880, 1048576 };
    std::vector<int64_t> T   = { 1, 4 };
    std::vector<int64_t> L   = { 16 };
    bool graph = false, sel_only = false, route_only = false;
    uint32_t seed = 7;
};

std::vector<int64_t> parse_list(const char * s) {
    std::vector<int64_t> v;
    for (const char * p = s; *p; ) {
        v.push_back(atoll(p));
        const char * c = strchr(p, ',');
        if (!c) {
            break;
        }
        p = c + 1;
    }
    return v;
}

__global__ void k_spin(long long cycles, int * sink) {
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {
    }
    if (threadIdx.x == 0 && sink) {
        *sink = 1;
    }
}

// spin the SMs in ~50 ms bursts for at least ms milliseconds and until two bursts in a row read the same SM clock
// (within 1%, at most 3 s: an idle GPU takes longer than 300 ms to reach its boost clock); return the last reading (MHz)
double warm_clocks(cudaStream_t st, int sms, double ms) {
    const long long cycles = 90000000; // ~50 ms at 1.8 GHz
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    double mhz = 0.0, prev = 0.0, spent = 0.0;
    while (spent < ms || (std::fabs(mhz - prev) > 0.01*mhz && spent < 3000.0)) {
        prev = mhz;
        CK(cudaEventRecord(e0, st));
        k_spin<<<2*sms, 32, 0, st>>>(cycles, nullptr);
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float t = 0.0f;
        CK(cudaEventElapsedTime(&t, e0, e1));
        spent += t;
        mhz = (double) cycles/(t*1e3);
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    return mhz;
}

// about ms milliseconds of full-occupancy memory sweeps: a light spin alone may leave an idle GPU below its boost clock
void burn_gpu(cudaStream_t st, void * buf, size_t bytes, double ms) {
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    double spent = 0.0;
    for (int i = 0; spent < ms; ++i) {
        CK(cudaEventRecord(e0, st));
        for (int k = 0; k < 8; ++k) {
            CK(cudaMemsetAsync(buf, (i + k) & 0xff, bytes, st));
        }
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float t = 0.0f;
        CK(cudaEventElapsedTime(&t, e0, e1));
        spent += t;
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
}

struct stats_t { double med, p25, p75, p90; };

stats_t stats(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    auto at = [&](double f) {
        const double x = f*(double) (v.size() - 1);
        const size_t i = (size_t) x;
        const double r = x - (double) i;
        return i + 1 < v.size() ? (1.0 - r)*v[i] + r*v[i + 1] : (double) v[i];
    };
    return { 1000.0*at(0.5), 1000.0*at(0.25), 1000.0*at(0.75), 1000.0*at(0.9) };
}

struct arm {
    std::string name;
    ggml_cuda_lsa_sel_opts o;
    std::function<void()> fn; // enqueues all L layers on the backend stream
    double bytes = 0.0;       // per layer, DRAM reads the arm must do
    cudaGraphExec_t ge = nullptr;
    double med = 0.0;         // median us of the L layers, set by bench_run::time
};

struct bench_run {
    ggml_backend_cuda_context * cctx;
    cudaStream_t st;
    void * flush;
    size_t flush_bytes;
    const bench_opts & o;
    std::mt19937 & rng;

    void time(std::vector<arm> & arms, int64_t n, int64_t T, int64_t L, const char * nlabel) {
        if (o.graph) {
            for (auto & a : arms) {
                ggml_cuda_lsa_sel_set_test_opts(&a.o);
                a.fn(); // pool sized before the capture
                CK(cudaStreamSynchronize(st));
                cudaGraph_t g;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
                a.fn();
                CK(cudaStreamEndCapture(st, &g));
                CK(cudaGraphInstantiate(&a.ge, g, nullptr, nullptr, 0));
                CK(cudaGraphDestroy(g));
            }
            ggml_cuda_lsa_sel_set_test_opts(nullptr);
        }
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        std::vector<std::vector<float>> ms(arms.size());
        std::vector<size_t> order(arms.size());
        for (size_t i = 0; i < order.size(); ++i) {
            order[i] = i;
        }
        for (int it = 0; it < o.warmup + o.iters; ++it) {
            std::shuffle(order.begin(), order.end(), rng);
            for (size_t k : order) {
                arm & a = arms[k];
                ggml_cuda_lsa_sel_set_test_opts(&a.o);
                CK(cudaMemsetAsync(flush, it & 0xff, flush_bytes, st));
                CK(cudaEventRecord(e0, st));
                if (a.ge) {
                    CK(cudaGraphLaunch(a.ge, st));
                } else {
                    a.fn();
                }
                CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1));
                float t = 0.0f;
                CK(cudaEventElapsedTime(&t, e0, e1));
                if (it >= o.warmup) {
                    ms[k].push_back(t);
                }
            }
        }
        ggml_cuda_lsa_sel_set_test_opts(nullptr);
        for (size_t k = 0; k < arms.size(); ++k) {
            const stats_t s = stats(ms[k]);
            arms[k].med = s.med;
            printf("%-34s %s %8lld %2lld %3lld %10.1f %9.2f %8.1f %8.1f %8.1f %8.1f\n", arms[k].name.c_str(), nlabel, (long long) n,
                    (long long) T, (long long) L, s.med, s.med/L, s.p25/L, s.p75/L, s.p90/L,
                    arms[k].bytes > 0 ? arms[k].bytes*L/(s.med*1e3) : 0.0);
            if (arms[k].ge) {
                CK(cudaGraphExecDestroy(arms[k].ge));
                arms[k].ge = nullptr;
            }
        }
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
        fflush(stdout);
    }
};

void header() {
    printf("%-34s %s %8s %2s %3s %10s %9s %8s %8s %8s %8s\n", "arm", "unit ", "n", "T", "L", "us total", "us/layer", "p25/l",
            "p75/l", "p90/l", "GB/s");
}

} // namespace

int lsa_page_bench_cuda(int argc, char ** argv) {
    bench_opts o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--iters" && i + 1 < argc)       { o.iters  = atoi(argv[++i]); }
        else if (a == "--warmup" && i + 1 < argc) { o.warmup = atoi(argv[++i]); }
        else if (a == "--nkv" && i + 1 < argc)    { o.nkv = parse_list(argv[++i]); }
        else if (a == "--T" && i + 1 < argc)      { o.T   = parse_list(argv[++i]); }
        else if (a == "--layers" && i + 1 < argc) { o.L   = parse_list(argv[++i]); }
        else if (a == "--seed" && i + 1 < argc)   { o.seed = (uint32_t) atoi(argv[++i]); }
        else if (a == "--graph")                  { o.graph = true; }
        else if (a == "--sel-only")               { o.sel_only = true; }
        else if (a == "--route-only")             { o.route_only = true; }
    }
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) {
        fprintf(stderr, "no CUDA device\n");
        return 77;
    }
    ggml_backend_cuda_context * cctx = (ggml_backend_cuda_context *) be->context;
    cudaStream_t st = cctx->stream();
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    const size_t flush_bytes = 4*(size_t) prop.l2CacheSize;
    void * flush = nullptr;
    CK(cudaMalloc(&flush, flush_bytes));
    std::mt19937 rng(o.seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    if (o.sel_only) {
        burn_gpu(st, flush, flush_bytes, 150.0); // the selector arms are short: start them at the clock they end at
    }
    const double mhz0 = warm_clocks(st, prop.multiProcessorCount, 1000.0);
    printf("device %s, %d SMs, L2 %.1f MiB; SM clock after warm-up %.0f MHz; %s; median/IQR/p90 of %d runs after %d warmup, "
            "arms in random order, L2 flushed before each\n", prop.name, prop.multiProcessorCount, prop.l2CacheSize/1048576.0, mhz0,
            o.graph ? "CUDA graph per arm" : "stream launches", o.iters, o.warmup);
    bench_run br = { cctx, st, flush, flush_bytes, o, rng };
    const float tau = 2.0f;

    // ---- selector only: scores precomputed, one select per layer
    if (!o.route_only) {
        header();
        for (int64_t nbs : { 784, 2048, 8192, 6272, 16384, 65536 }) {
            const int64_t B = nbs == 6272 || nbs == 16384 || nbs == 65536 ? 16 : 128;
            const int64_t n_kv = nbs*B;
            const int64_t kb = std::max<int64_t>(1, std::min<int64_t>(nbs, (int64_t) (0.195*n_kv)/B));
            for (int64_t T : o.T) {
                for (int64_t L : o.L) {
                    const int shared = T > 1 ? 1 : 0;
                    ggml_init_params ip = { (size_t) (L*4 + 8)*ggml_tensor_overhead(), nullptr, true };
                    ggml_context * ctx = ggml_init(ip);
                    ggml_tensor * cpos = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nbs);
                    ggml_tensor * qpos = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, T);
                    std::vector<ggml_tensor *> S(L), sel(L);
                    for (int64_t l = 0; l < L; ++l) {
                        S[l]   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nbs, T);
                        sel[l] = ggml_lsa_block_select(ctx, S[l], cpos, qpos, (int) B, 4096, 256, (int) kb, shared);
                    }
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                    const std::vector<float> cp = block_positions(nbs, B);
                    std::vector<float> qp(T), hs(nbs*T);
                    for (int64_t t = 0; t < T; ++t) {
                        qp[t] = cp[nbs - 1] + (float) B + (float) (t - T + 1);
                    }
                    ggml_backend_tensor_set(cpos, cp.data(), 0, cp.size()*4);
                    ggml_backend_tensor_set(qpos, qp.data(), 0, qp.size()*4);
                    for (int64_t l = 0; l < L; ++l) {
                        for (auto & v : hs) {
                            v = nd(rng);
                        }
                        ggml_backend_tensor_set(S[l], hs.data(), 0, hs.size()*4);
                    }
                    auto layers = [&]() { for (int64_t l = 0; l < L; ++l) { ggml_cuda_lsa_block_select(*cctx, sel[l]); } };
                    std::vector<arm> arms = {
                        { "sel legacy",          opts(0, 0, 0, 0), layers, 4.0*nbs*T },
                        { "sel FAST",            opts(1, 0, 0, 0), layers, 4.0*nbs*T },
                        { "sel WIDE",            opts(0, 1, 0, 0), layers, 4.0*nbs*T },
                        { "sel FAST+WIDE",       opts(1, 1, 0, 0), layers, 4.0*nbs*T },
                        { "sel prefilter",       opts(1, 1, 0, 2), layers, 4.0*nbs*T },
                    };
                    if (T > 1) {
                        arms.push_back({ "sel SHARED_ONCE",     opts(1, 1, 1, 0), layers, 4.0*nbs*T });
                    }
                    br.time(arms, nbs, T, L, B == 16 ? "u16  " : "p128 ");
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                }
            }
        }
    }

    // ---- full routing per layer
    if (!o.sel_only) {
        header();
        const int64_t d = 64, B = 128;
        const int window = 4096, sinks = 128;
        const int nw32 = ggml_lsa_page_words(d, 4), nw8 = GGML_LSA_SUB8_N*GGML_LSA_SUB8_W;
        const int nwb = ggml_lsa_sub_words(GGML_LSA_PAGE_FMT_BOX4), nwh = ggml_lsa_sub_words(GGML_LSA_PAGE_FMT_HYB);
        for (int64_t n_kv : o.nkv) {
            const int64_t nbs = n_kv/B;
            const int64_t keep = (int64_t) (0.195*n_kv);
            const int64_t ku = std::max<int64_t>(1, std::min<int64_t>(nbs, keep/B));
            const int64_t kc = std::min<int64_t>(nbs, (int64_t) std::ceil(2.0*keep/B));
            const std::vector<uint8_t> rows = q8_rows(rng, d, n_kv);
            std::vector<uint32_t> w32((size_t) nw32*nbs), w8((size_t) nw8*nbs), wb((size_t) nwb*nbs), wh((size_t) nwh*nbs);
            for (int64_t p = 0; p < nbs; ++p) {
                const size_t rs = ggml_row_size(GGML_TYPE_Q8_0, d);
                ggml_lsa_page_build_ref(rows.data(), rs, GGML_TYPE_Q8_0, d, B, p, 4, w32.data() + p*nw32);
                ggml_lsa_sub8_build_ref(rows.data(), rs, GGML_TYPE_Q8_0, p, w8.data() + p*nw8);
                ggml_lsa_sub_build_ref(rows.data(), rs, GGML_TYPE_Q8_0, p, GGML_LSA_PAGE_FMT_BOX4, wb.data() + p*nwb);
                ggml_lsa_sub_build_ref(rows.data(), rs, GGML_TYPE_Q8_0, p, GGML_LSA_PAGE_FMT_HYB, wh.data() + p*nwh);
            }
            for (int64_t T : o.T) {
                for (int64_t L : o.L) {
                    const int sh = T > 1 ? 1 : 0;
                    ggml_init_params ip = { (size_t) (L*64 + 16)*ggml_tensor_overhead(), nullptr, true };
                    ggml_context * ctx = ggml_init(ip);
                    ggml_tensor * q    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, T);
                    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, T);
                    ggml_tensor * cpos = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_kv);
                    ggml_tensor * cpb  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nbs);
                    ggml_tensor * qpos = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, T);
                    ggml_tensor * ids  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
                    // writer id lists of a 4-row ubatch: one page sealing, nothing sealing (all -1), two pages (boundary)
                    ggml_tensor * ids_seal  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
                    ggml_tensor * ids_noop  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
                    ggml_tensor * ids_cross = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
                    struct layer_t {
                        ggml_tensor * idx, * S, * sel1, * sel2, * selc, * ul, * selu, * ps32, * sp32, * sc32, * wr32, * ps8, * sp8, * rr8, * sc8, * wr8;
                        ggml_tensor * w32[4], * w8[4]; // seal, no-op, crossing, full rebuild
                        // dual-box 272 B (b) and hybrid 528 B (h): select, x2 rerank, score only, writer, writers as above
                        ggml_tensor * psb, * spb, * rrb, * scb, * wrb, * wb[4];
                        ggml_tensor * psh, * sph, * rrh, * sch, * wrh, * wh[4];
                    };
                    std::vector<layer_t> ly(L);
                    for (auto & l : ly) {
                        l.idx  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, d, n_kv);
                        l.S    = ggml_mul_mat(ctx, l.idx, q);
                        l.sel1 = ggml_lsa_block_select_cells(ctx, l.S, mask, cpos, qpos, (int) B, tau, window, sinks, (int) kc, sh);
                        l.sel2 = ggml_lsa_block_select_cells_gated_ext(ctx, l.S, mask, cpos, qpos, (int) B, tau, window, sinks, (int) ku,
                                l.sel1, 1, sh);
                        l.selc = ggml_lsa_block_select_cells(ctx, l.S, mask, cpb, qpos, (int) B, tau, window, sinks, (int) ku, sh);
                        l.ul   = ggml_lsa_unit_lse(ctx, l.idx, q, mask, (int) B, tau);
                        l.selu = ggml_lsa_block_select_cells(ctx, l.ul, nullptr, cpb, qpos, 1, 1.0f, window, sinks - (int) B + 1, (int) ku, sh);
                        l.ps32 = ggml_lsa_page_new(ctx, d, 4, nbs, 1);
                        l.sp32 = ggml_lsa_page_select(ctx, q, l.ps32, cpb, qpos, nbs, (int) B, 4, tau, window, sinks, (int) ku, sh);
                        l.sc32 = ggml_lsa_page_score(ctx, q, l.ps32, nbs, (int) B, 4, tau);
                        l.wr32 = ggml_lsa_page_write(ctx, l.ps32, l.idx, ids, 0, (int) B, 4);
                        l.ps8  = ggml_lsa_sub8_new(ctx, nbs, 1);
                        l.sp8  = ggml_lsa_sub8_select(ctx, q, l.ps8, cpb, qpos, nbs, tau, window, sinks, (int) ku, sh);
                        l.rr8  = ggml_lsa_sub8_rerank(ctx, q, l.ps8, l.idx, cpb, qpos, mask, nbs, tau, window, sinks, (int) ku, sh, 2);
                        l.sc8  = ggml_lsa_sub8_score(ctx, q, l.ps8, nbs, tau);
                        l.wr8  = ggml_lsa_sub8_write(ctx, l.ps8, l.idx, ids, 0);
                        l.psb  = ggml_lsa_sub_new(ctx, GGML_LSA_PAGE_FMT_BOX4, nbs, 1);
                        l.spb  = ggml_lsa_sub_select(ctx, q, l.psb, cpb, qpos, nbs, tau, window, sinks, (int) ku, sh, GGML_LSA_PAGE_FMT_BOX4);
                        l.rrb  = ggml_lsa_sub_rerank(ctx, q, l.psb, l.idx, cpb, qpos, mask, nbs, tau, window, sinks, (int) ku, sh, 2,
                                GGML_LSA_PAGE_FMT_BOX4);
                        l.scb  = ggml_lsa_sub_score(ctx, q, l.psb, nbs, tau, GGML_LSA_PAGE_FMT_BOX4, cpb, qpos, window, sinks, 0);
                        l.wrb  = ggml_lsa_sub_write(ctx, l.psb, l.idx, ids, 0, GGML_LSA_PAGE_FMT_BOX4);
                        l.psh  = ggml_lsa_sub_new(ctx, GGML_LSA_PAGE_FMT_HYB, nbs, 1);
                        l.sph  = ggml_lsa_sub_select(ctx, q, l.psh, cpb, qpos, nbs, tau, window, sinks, (int) ku, sh, GGML_LSA_PAGE_FMT_HYB);
                        l.rrh  = ggml_lsa_sub_rerank(ctx, q, l.psh, l.idx, cpb, qpos, mask, nbs, tau, window, sinks, (int) ku, sh, 2,
                                GGML_LSA_PAGE_FMT_HYB);
                        l.sch  = ggml_lsa_sub_score(ctx, q, l.psh, nbs, tau, GGML_LSA_PAGE_FMT_HYB, cpb, qpos, window, sinks, 0);
                        l.wrh  = ggml_lsa_sub_write(ctx, l.psh, l.idx, ids, 0, GGML_LSA_PAGE_FMT_HYB);
                        ggml_tensor * wid[3] = { ids_seal, ids_noop, ids_cross };
                        for (int k = 0; k < 4; ++k) {
                            l.w32[k] = ggml_lsa_page_write(ctx, l.ps32, l.idx, k < 3 ? wid[k] : nullptr, k < 3 ? 0 : nbs, (int) B, 4);
                            l.w8[k]  = ggml_lsa_sub8_write(ctx, l.ps8, l.idx, k < 3 ? wid[k] : nullptr, k < 3 ? 0 : nbs);
                            l.wb[k]  = ggml_lsa_sub_write(ctx, l.psb, l.idx, k < 3 ? wid[k] : nullptr, k < 3 ? 0 : nbs, GGML_LSA_PAGE_FMT_BOX4);
                            l.wh[k]  = ggml_lsa_sub_write(ctx, l.psh, l.idx, k < 3 ? wid[k] : nullptr, k < 3 ? 0 : nbs, GGML_LSA_PAGE_FMT_HYB);
                        }
                    }
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                    if (!buf) {
                        fprintf(stderr, "skip n_kv %lld T %lld L %lld: out of memory\n", (long long) n_kv, (long long) T, (long long) L);
                        ggml_free(ctx);
                        continue;
                    }
                    ggml_backend_buffer_clear(buf, 0);
                    std::vector<float> hq(d*T), hc(n_kv), hb(nbs), hp(T);
                    for (auto & v : hq) {
                        v = 3.0f*nd(rng);
                    }
                    for (int64_t i = 0; i < n_kv; ++i) {
                        hc[i] = (float) i;
                    }
                    for (int64_t b = 0; b < nbs; ++b) {
                        hb[b] = (float) (b*B);
                    }
                    std::vector<int32_t> hid(T);
                    for (int64_t t = 0; t < T; ++t) {
                        hp[t]  = (float) (n_kv - T + t);
                        hid[t] = (int32_t) ((n_kv - T + t)/B);
                    }
                    ggml_backend_tensor_set(q, hq.data(), 0, hq.size()*4);
                    ggml_backend_tensor_set(cpos, hc.data(), 0, hc.size()*4);
                    ggml_backend_tensor_set(cpb, hb.data(), 0, hb.size()*4);
                    ggml_backend_tensor_set(qpos, hp.data(), 0, hp.size()*4);
                    ggml_backend_tensor_set(ids, hid.data(), 0, hid.size()*4);
                    // the T decode rows end on a page boundary: one distinct page, the writer writes it once
                    std::vector<int32_t> uid = hid;
                    std::sort(uid.begin(), uid.end());
                    const int64_t n_wp = std::unique(uid.begin(), uid.end()) - uid.begin();
                    const std::string wt = "write T=" + std::to_string(T) + " (" + std::to_string(n_wp) + " sealed page" +
                            (n_wp > 1 ? "s)" : ")");
                    const double wtb = 68.0*B*n_wp;
                    const int32_t pl = (int32_t) (nbs - 2);
                    const int32_t i_seal[4] = { pl, pl, pl, pl }, i_noop[4] = { -1, -1, -1, -1 }, i_cross[4] = { pl, pl, pl + 1, pl + 1 };
                    ggml_backend_tensor_set(ids_seal, i_seal, 0, sizeof(i_seal));
                    ggml_backend_tensor_set(ids_noop, i_noop, 0, sizeof(i_noop));
                    ggml_backend_tensor_set(ids_cross, i_cross, 0, sizeof(i_cross));
                    for (auto & l : ly) {
                        ggml_backend_tensor_set(l.idx, rows.data(), 0, rows.size());
                        ggml_backend_tensor_set(l.ps32, w32.data(), 0, w32.size()*4);
                        ggml_backend_tensor_set(l.ps8, w8.data(), 0, w8.size()*4);
                        ggml_backend_tensor_set(l.psb, wb.data(), 0, wb.size()*4);
                        ggml_backend_tensor_set(l.psh, wh.data(), 0, wh.size()*4);
                    }
                    CK(cudaStreamSynchronize(st));
                    auto each = [&](const std::function<void(layer_t &)> & f) { return [&ly, f]() { for (auto & l : ly) { f(l); } }; };
                    auto sel = [&](ggml_tensor * t) { ggml_cuda_lsa_block_select(*cctx, t); };
                    const double ib = (double) rows.size(), Sb = 4.0*n_kv*T, Mb = 2.0*n_kv*T;
                    const double p32 = 4.0*nw32*nbs, p8 = 4.0*nw8*nbs, rrb = p8 + 0.39*ib; // stage 2 reads the candidates' index rows
                    const double pb = 4.0*nwb*nbs, ph = 4.0*nwh*nbs;
                    const ggml_cuda_lsa_sel_opts leg = opts(0, 0, 0, 0), def = opts(-1, -1, -1, 0), pre = opts(-1, -1, 0, 2);
                    std::vector<arm> arms = {
                        { "mmvq + 2 sel, legacy selector",  leg, each([&](layer_t & l) { ggml_cuda_mul_mat_vec_q(*cctx, l.idx, q, nullptr, l.S);
                            sel(l.sel1); sel(l.sel2); }), ib + 3*Sb + 2*Mb },
                        { "mmvq + 2 sel, new selector",     def, each([&](layer_t & l) { ggml_cuda_mul_mat_vec_q(*cctx, l.idx, q, nullptr, l.S);
                            sel(l.sel1); sel(l.sel2); }), ib + 3*Sb + 2*Mb },
                        { "mmvq + 1 sel (collapse, cpos_b)", def, each([&](layer_t & l) { ggml_cuda_mul_mat_vec_q(*cctx, l.idx, q, nullptr, l.S);
                            sel(l.selc); }), ib + 2*Sb + Mb },
                        { "Q8 unit lse + 1 sel",            def, each([&](layer_t & l) { ggml_cuda_lsa_unit_lse(*cctx, l.ul); sel(l.selu); }),
                            ib + Mb },
                        { "page 32B select",                def, each([&](layer_t & l) { sel(l.sp32); }), p32 },
                        { "page 32B score only",            def, each([&](layer_t & l) { sel(l.sc32); }), p32 },
                        { "page 32B " + wt + " + select",  def, each([&](layer_t & l) { sel(l.wr32); sel(l.sp32); }), p32 + wtb },
                        { "page 32B write 1 page (seal)",   def, each([&](layer_t & l) { sel(l.w32[0]); }), 68.0*B },
                        { "page 32B write none (all -1)",   def, each([&](layer_t & l) { sel(l.w32[1]); }), 0.0 },
                        { "page 32B write 2 pages (cross)", def, each([&](layer_t & l) { sel(l.w32[2]); }), 2*68.0*B },
                        { "sub8 256B select",               def, each([&](layer_t & l) { sel(l.sp8); }), p8 },
                        { "sub8 256B fused prefilter",      pre, each([&](layer_t & l) { sel(l.sp8); }), p8 },
                        { "sub8 256B x2 rerank",            def, each([&](layer_t & l) { sel(l.rr8); }), rrb },
                        { "sub8 256B x2 rerank prefilter",  pre, each([&](layer_t & l) { sel(l.rr8); }), rrb },
                        { "sub8 256B score only",           def, each([&](layer_t & l) { sel(l.sc8); }), p8 },
                        { "sub8 256B " + wt,               def, each([&](layer_t & l) { sel(l.wr8); }), wtb },
                        { "sub8 256B write 1 page (seal)",  def, each([&](layer_t & l) { sel(l.w8[0]); }), 68.0*B },
                        { "sub8 256B write none (all -1)",  def, each([&](layer_t & l) { sel(l.w8[1]); }), 0.0 },
                        { "sub8 256B write 2 pages (cross)", def, each([&](layer_t & l) { sel(l.w8[2]); }), 2*68.0*B },
                        { "sub8 256B " + wt + " + x2 rerank", def, each([&](layer_t & l) { sel(l.wr8); sel(l.rr8); }), rrb + wtb },
                        { "box 272B select",                def, each([&](layer_t & l) { sel(l.spb); }), pb },
                        { "box 272B select prefilter",      pre, each([&](layer_t & l) { sel(l.spb); }), pb },
                        { "box 272B x2 rerank",             def, each([&](layer_t & l) { sel(l.rrb); }), pb + 0.39*ib },
                        { "box 272B score only",            def, each([&](layer_t & l) { sel(l.scb); }), pb },
                        { "box 272B " + wt,                def, each([&](layer_t & l) { sel(l.wrb); }), wtb },
                        { "box 272B write 1 page (seal)",   def, each([&](layer_t & l) { sel(l.wb[0]); }), 68.0*B },
                        { "box 272B write none (all -1)",   def, each([&](layer_t & l) { sel(l.wb[1]); }), 0.0 },
                        { "box 272B write 2 pages (cross)", def, each([&](layer_t & l) { sel(l.wb[2]); }), 2*68.0*B },
                        { "box 272B " + wt + " + x2 rerank", def, each([&](layer_t & l) { sel(l.wrb); sel(l.rrb); }), pb + 0.39*ib + wtb },
                        { "hyb 528B select",                def, each([&](layer_t & l) { sel(l.sph); }), ph },
                        { "hyb 528B select prefilter",      pre, each([&](layer_t & l) { sel(l.sph); }), ph },
                        { "hyb 528B x2 rerank",             def, each([&](layer_t & l) { sel(l.rrh); }), ph + 0.39*ib },
                        { "hyb 528B score only",            def, each([&](layer_t & l) { sel(l.sch); }), ph },
                        { "hyb 528B " + wt,                def, each([&](layer_t & l) { sel(l.wrh); }), wtb },
                        { "hyb 528B write 1 page (seal)",   def, each([&](layer_t & l) { sel(l.wh[0]); }), 68.0*B },
                        { "hyb 528B write none (all -1)",   def, each([&](layer_t & l) { sel(l.wh[1]); }), 0.0 },
                        { "hyb 528B write 2 pages (cross)", def, each([&](layer_t & l) { sel(l.wh[2]); }), 2*68.0*B },
                        { "hyb 528B " + wt + " + x2 rerank", def, each([&](layer_t & l) { sel(l.wrh); sel(l.rrh); }), ph + 0.39*ib + wtb },
                    };
                    if (T == o.T.front()) { // the full rebuild once per size (state restore / invalidation cost)
                        arms.push_back({ "page 32B full rebuild",       def, each([&](layer_t & l) { sel(l.w32[3]); }), ib });
                        arms.push_back({ "sub8 256B full rebuild",      def, each([&](layer_t & l) { sel(l.w8[3]); }), ib });
                        arms.push_back({ "box 272B full rebuild",       def, each([&](layer_t & l) { sel(l.wb[3]); }), ib });
                        arms.push_back({ "hyb 528B full rebuild",       def, each([&](layer_t & l) { sel(l.wh[3]); }), ib });
                    }
                    br.time(arms, n_kv, T, L, "cells");
                    // T = 1 append with a fixed writer node: one step in B seals a page, the other B - 1 run the writer on all -1
                    auto med_of = [&](const std::string & name) {
                        for (const auto & a : arms) {
                            if (a.name == name) {
                                return a.med;
                            }
                        }
                        return 0.0;
                    };
                    printf("  write-on-seal per decode step (%lld layers), C_avg = C_noop + (C_seal - C_noop)/%lld:", (long long) L,
                            (long long) B);
                    for (const char * f : { "page 32B", "sub8 256B", "box 272B", "hyb 528B" }) {
                        const double c_seal = med_of(std::string(f) + " write 1 page (seal)");
                        const double c_noop = med_of(std::string(f) + " write none (all -1)");
                        printf(" %s %.2f us (seal %.2f, none %.2f)", f, c_noop + (c_seal - c_noop)/(double) B, c_seal, c_noop);
                    }
                    printf("\n");
                    printf("  budgets: keep %lld cells, ku %lld, kc %lld of %lld pages; VRAM/layer: Q8 index %.2f MiB, page 32B %.3f MiB, "
                            "sub8 256B %.3f MiB, box 272B %.3f MiB, hyb 528B %.3f MiB, S %.2f MiB\n", (long long) keep, (long long) ku,
                            (long long) kc, (long long) nbs, ib/1048576.0, p32/1048576.0, p8/1048576.0, pb/1048576.0, ph/1048576.0,
                            Sb/1048576.0);
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                }
            }
        }
    }
    const double mhz1 = warm_clocks(st, prop.multiProcessorCount, 50.0);
    printf("SM clock at the end %.0f MHz (start %.0f)%s\n", mhz1, mhz0, std::fabs(mhz1 - mhz0) > 0.05*mhz0 ? " - clocks moved, suspect" : "");
    CK(cudaFree(flush));
    ggml_backend_free(be);
    return 0;
}
