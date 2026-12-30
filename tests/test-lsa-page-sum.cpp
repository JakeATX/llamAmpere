// LLAMA_LSA_PAGE_SUM compact page summaries (ggml-lsa-page.h):
//   --test               codec, CPU op vs reference, full vs incremental writer, score and select parity, edge cases,
//                        dual-box / hybrid bound guarantees and z-max picks,
//                        GPU vs CPU bit parity when a GPU backend is present, config parse (off = unchanged), recall@k
//   --cpu-only           the same checks on the CPU backend only (no GPU backend is created), no recall
//   --parity-only        the checks without recall, plus the CUDA select-variant sweep
//   --bench              CUDA timings (test-lsa-page-sum-cuda.cu; needs a CUDA build and a free GPU)
//   --recall-dump <pfx>  recall@k on real index keys: <pfx>.idx.f32 F32 [d, n] (rms-normalized index keys) and
//                        <pfx>.qi.f32 F32 [d, T] (index queries), d set by --d (default 64)

#include "ggml.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-lsa-page.h"
#include "../src/llama-lsa.h"
#include "test-portable-env.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#ifdef LSA_PAGE_SUM_CUDA
int lsa_page_bench_cuda(int argc, char ** argv);
int lsa_sel_parity_cuda(ggml_backend_t cpu, ggml_backend_t gpu);
#endif

static int g_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { ++g_fail; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

static std::vector<float> rms_rows(std::vector<float> x, int64_t d) {
    for (size_t r = 0; r < x.size()/d; ++r) {
        double s = 0.0;
        for (int64_t i = 0; i < d; ++i) {
            s += (double) x[r*d + i]*x[r*d + i];
        }
        const float f = (float) (1.0/std::sqrt(s/d + 1e-12));
        for (int64_t i = 0; i < d; ++i) {
            x[r*d + i] *= f;
        }
    }
    return x;
}

static std::vector<uint8_t> to_type(const std::vector<float> & x, ggml_type type, int64_t d) {
    const int64_t n = (int64_t) x.size()/d;
    std::vector<uint8_t> out(ggml_row_size(type, d)*n);
    if (type == GGML_TYPE_F32) {
        memcpy(out.data(), x.data(), out.size());
    } else {
        ggml_quantize_chunk(type, x.data(), out.data(), 0, n, d, nullptr);
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// codec

static void test_codec() {
    for (int bits : { 2, 4, 8 }) {
        for (int64_t d : { 64, 128, 256 }) {
            const int nw = ggml_lsa_page_words(d, bits);
            std::vector<uint32_t> used(nw, 0);
            for (int i = 0; i < d; ++i) {
                int w = 0, s = 0;
                ggml_lsa_page_pos(i, bits, &w, &s);
                const uint32_t m = (bits == 8 ? 0xffu : (1u << bits) - 1u) << s;
                CHECK(w >= 0 && w < nw && (used[w] & m) == 0, "layout overlap bits %d d %lld channel %d", bits, (long long) d, i);
                used[w] |= m;
            }
            for (int w = 0; w < nw; ++w) {
                CHECK(used[w] == 0xffffffffu, "layout hole bits %d word %d", bits, w);
            }
        }
        // field -> code -> dequantized value is the nearest level (2 bits: the level of the step), clipped
        const float unit = ggml_lsa_page_unit(bits);
        for (float mu = -5.0f; mu <= 5.0f; mu += 0.01f) {
            const float x = mu*ggml_lsa_page_inv_step(bits);
            uint32_t w[16] = { 0 };
            w[0] = ggml_lsa_page_field(x, bits);
            const float v = ggml_lsa_page_code(w, 0, bits)*unit;
            const float lim = bits == 2 ? 0.75f : bits == 4 ? 1.75f : 127.0f/32.0f;
            const float want = bits == 2 ? std::min(lim, std::max(-lim, (std::floor(mu*2.0f) + 0.5f)*0.5f)) :
                std::min(lim, std::max(-lim, std::rint(x)*unit));
            CHECK(std::fabs(v - want) < 1e-6f, "codec bits %d mu %.3f got %.4f want %.4f", bits, mu, v, want);
        }
    }
}

// reference build vs a double-precision centroid: the codes agree except next to a rounding boundary
static void test_build_vs_double(std::mt19937 & rng) {
    const int64_t d = 64, B = 128, np = 16;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(d*B*np);
    for (auto & v : x) {
        v = nd(rng);
    }
    x = rms_rows(x, d);
    for (int bits : { 2, 4, 8 }) {
        std::vector<uint32_t> w(ggml_lsa_page_words(d, bits));
        int near = 0;
        for (int64_t p = 0; p < np; ++p) {
            ggml_lsa_page_build_ref((const uint8_t *) x.data(), d*sizeof(float), GGML_TYPE_F32, d, B, p, bits, w.data());
            for (int64_t i = 0; i < d; ++i) {
                double s = 0.0;
                for (int64_t r = 0; r < B; ++r) {
                    s += x[(p*B + r)*d + i];
                }
                const double xs = s/B*ggml_lsa_page_inv_step(bits);
                const double q  = bits == 2 ? std::floor(xs) : std::nearbyint(xs);
                const double fr = bits == 2 ? xs - std::floor(xs) : xs - std::floor(xs) - 0.5;
                if (std::fabs(bits == 2 ? std::min(fr, 1.0 - fr) : fr) < 1e-4) {
                    ++near;
                    continue;
                }
                const int lo = bits == 2 ? -2 : bits == 4 ? -7 : -127, hi = bits == 2 ? 1 : bits == 4 ? 7 : 127;
                const int want_i = (int) std::min<double>(hi, std::max<double>(lo, q));
                const int want = bits == 2 ? 2*want_i + 1 : want_i;
                CHECK(ggml_lsa_page_code(w.data(), (int) i, bits) == want, "centroid code bits %d page %lld ch %lld", bits,
                        (long long) p, (long long) i);
            }
        }
        GGML_UNUSED(near);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// graph helpers

struct gctx {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_cgraph *         gf  = nullptr;
    explicit gctx(size_t n_tensors = 64) {
        ggml_init_params ip = { n_tensors*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        gf  = ggml_new_graph(ctx);
    }
    void alloc(ggml_backend_t be) {
        buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        GGML_ASSERT(buf);
    }
    ~gctx() {
        if (buf) { ggml_backend_buffer_free(buf); }
        ggml_free(ctx);
    }
};

static bool supported(ggml_backend_t be, const ggml_cgraph * gf) {
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    for (int i = 0; i < ggml_graph_n_nodes(const_cast<ggml_cgraph *>(gf)); ++i) {
        ggml_tensor * n = ggml_graph_node(const_cast<ggml_cgraph *>(gf), i);
        if (!ggml_backend_dev_supports_op(dev, n)) {
            fprintf(stderr, "  %s: %s not supported\n", ggml_backend_name(be), ggml_get_name(n));
            return false;
        }
    }
    return true;
}

// writer on a backend: full rebuild of pages [0, nfull), or incremental writes as the rows arrive in chunks
static std::vector<uint32_t> run_writer(ggml_backend_t be, const std::vector<uint8_t> & rows, ggml_type type, int64_t d,
        int64_t n_kv, int64_t B, int bits, bool incremental) {
    const int64_t np = n_kv/B;
    const int     nw = ggml_lsa_page_words(d, bits);
    const int     max_ids = 40;
    gctx g;
    ggml_tensor * tr  = ggml_new_tensor_2d(g.ctx, type, d, n_kv);
    ggml_tensor * ps  = ggml_lsa_page_new(g.ctx, d, bits, np, 1);
    ggml_tensor * ids = incremental ? ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, max_ids) : nullptr;
    ggml_tensor * w   = ggml_lsa_page_write(g.ctx, ps, tr, ids, incremental ? 0 : np, (int) B, bits);
    ggml_build_forward_expand(g.gf, w);
    g.alloc(be);
    std::vector<uint32_t> out((size_t) nw*np, 0);
    if (!supported(be, g.gf)) {
        ++g_fail;
        return out;
    }
    ggml_backend_buffer_clear(g.buf, 0);
    const size_t rs = ggml_row_size(type, d);
    if (!incremental) {
        ggml_backend_tensor_set(tr, rows.data(), 0, rows.size());
        ggml_backend_graph_compute(be, g.gf);
    } else {
        static const int steps[] = { 1, 4, 8, 37, 1, 1, 5, 8, 2, 30 };
        int64_t c0 = 0;
        for (int s = 0; c0 < n_kv; ++s) {
            const int64_t c1 = std::min<int64_t>(n_kv, c0 + steps[s % 10]);
            ggml_backend_tensor_set(tr, rows.data() + c0*rs, c0*rs, (c1 - c0)*rs);
            std::vector<int32_t> id(max_ids, -1);
            for (int64_t c = c0; c < c1; ++c) {
                id[c - c0] = (int32_t) std::min<int64_t>(c/B, np - 1);
            }
            id[c1 - c0] = id[0]; // a duplicate (written once)
            ggml_backend_tensor_set(ids, id.data(), 0, id.size()*sizeof(int32_t));
            ggml_backend_graph_compute(be, g.gf);
            c0 = c1;
        }
    }
    ggml_backend_tensor_get(ps, out.data(), 0, out.size()*sizeof(uint32_t));
    return out;
}

struct sel_case {
    int64_t n_kv, T, window, sinks, kb;
    int     shared;
};

struct sel_out {
    std::vector<float> score, sel_page, sel_ref;
    bool ok = false;
};

// page scores and both picks (fused page select, and the plain select over the score node) on a backend
static sel_out run_select(ggml_backend_t be, const std::vector<uint32_t> & words, const std::vector<float> & q, int64_t d,
        int64_t np, int64_t B, int bits, float tau, const sel_case & c) {
    const int64_t nbs = std::min<int64_t>((c.n_kv + B - 1)/B, np);
    gctx g;
    ggml_tensor * tq   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, d, c.T);
    ggml_tensor * ps   = ggml_lsa_page_new(g.ctx, d, bits, np, 1);
    ggml_tensor * cpos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, std::max<int64_t>(c.n_kv, nbs*B));
    ggml_tensor * qpos = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1, c.T);
    ggml_tensor * S    = ggml_lsa_page_score(g.ctx, tq, ps, nbs, (int) B, bits, tau);
    ggml_tensor * sa   = ggml_lsa_page_select(g.ctx, tq, ps, cpos, qpos, nbs, (int) B, bits, tau, (int) c.window, (int) c.sinks,
            (int) c.kb, c.shared);
    ggml_tensor * sb   = ggml_lsa_block_select(g.ctx, S, cpos, qpos, (int) B, (int) c.window, (int) c.sinks, (int) c.kb, c.shared);
    ggml_build_forward_expand(g.gf, sa);
    ggml_build_forward_expand(g.gf, sb);
    g.alloc(be);
    sel_out o;
    if (!supported(be, g.gf)) {
        ++g_fail;
        return o;
    }
    std::vector<float> cp(ggml_nelements(cpos)), qp(c.T);
    for (size_t i = 0; i < cp.size(); ++i) {
        cp[i] = (float) i;
    }
    for (int64_t t = 0; t < c.T; ++t) {
        qp[t] = (float) (c.n_kv - c.T + t);
    }
    ggml_backend_tensor_set(tq, q.data(), 0, q.size()*sizeof(float));
    ggml_backend_tensor_set(ps, words.data(), 0, words.size()*sizeof(uint32_t));
    ggml_backend_tensor_set(cpos, cp.data(), 0, cp.size()*sizeof(float));
    ggml_backend_tensor_set(qpos, qp.data(), 0, qp.size()*sizeof(float));
    ggml_backend_graph_compute(be, g.gf);
    o.score.resize(nbs*c.T);
    o.sel_page.resize(nbs*c.T);
    o.sel_ref.resize(nbs*c.T);
    ggml_backend_tensor_get(S,  o.score.data(),    0, o.score.size()*sizeof(float));
    ggml_backend_tensor_get(sa, o.sel_page.data(), 0, o.sel_page.size()*sizeof(float));
    ggml_backend_tensor_get(sb, o.sel_ref.data(),  0, o.sel_ref.size()*sizeof(float));
    o.ok = true;
    return o;
}

static void test_ops(ggml_backend_t cpu, ggml_backend_t gpu, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int64_t B = 128;
    for (int64_t d : { 64, 128 }) {
        for (int64_t n_kv : { 1000, 1280 }) {
            std::vector<float> x(d*n_kv);
            for (int64_t r = 0; r < n_kv; ++r) { // slowly drifting topic per page plus noise
                for (int64_t i = 0; i < d; ++i) {
                    x[r*d + i] = 0.8f*std::sin(0.37f*(float) i + 0.011f*(float) r) + nd(rng);
                }
            }
            x = rms_rows(x, d);
            const int64_t np = n_kv/B;
            for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
                const std::vector<uint8_t> rows = to_type(x, type, d);
                const size_t rs = ggml_row_size(type, d);
                for (int bits : { 2, 4, 8 }) {
                    if (d != 64 && bits != 4 && type != GGML_TYPE_Q8_0) {
                        continue; // d = 128 once per bit width
                    }
                    const int nw = ggml_lsa_page_words(d, bits);
                    std::vector<uint32_t> ref((size_t) nw*np);
                    for (int64_t p = 0; p < np; ++p) {
                        ggml_lsa_page_build_ref(rows.data(), rs, type, d, B, p, bits, ref.data() + p*nw);
                    }
                    for (ggml_backend_t be : { cpu, gpu }) {
                        if (!be) {
                            continue;
                        }
                        const auto full = run_writer(be, rows, type, d, n_kv, B, bits, false);
                        const auto inc  = run_writer(be, rows, type, d, n_kv, B, bits, true);
                        CHECK(full == ref, "%s full writer != reference (d %lld n_kv %lld %s bits %d)", ggml_backend_name(be),
                                (long long) d, (long long) n_kv, ggml_type_name(type), bits);
                        CHECK(inc == ref, "%s incremental writer != reference (d %lld n_kv %lld %s bits %d)", ggml_backend_name(be),
                                (long long) d, (long long) n_kv, ggml_type_name(type), bits);
                    }
                    if (type != GGML_TYPE_Q8_0) {
                        continue; // scores and picks once per (d, n_kv, bits)
                    }
                    static const sel_case cases[] = {
                        { 0, 1, 0, 0, 3, 0 }, { 0, 4, 0, 0, 3, 0 }, { 0, 4, 0, 0, 3, 1 }, { 0, 4, 0, 0, 3, 2 },
                        { 0, 8, 300, 256, 2, 1 }, { 0, 8, 300, 256, 2, 2 }, { 0, 1, 300, 256, 100, 0 }, { 0, 4, 0, 128, 1, 0 },
                    };
                    for (sel_case c : cases) {
                        c.n_kv = n_kv;
                        std::vector<float> q(d*c.T);
                        for (auto & v : q) {
                            v = 20.0f*nd(rng);
                        }
                        if (c.T == 4) {
                            std::fill(q.begin() + d, q.begin() + 2*d, 0.0f); // a zero row: all scores 0
                        }
                        const float tau = 2.0f;
                        const sel_out oc = run_select(cpu, ref, q, d, np, B, bits, tau, c);
                        if (!oc.ok) {
                            continue;
                        }
                        const int64_t nbs = std::min<int64_t>((n_kv + B - 1)/B, np);
                        std::vector<int8_t> q8(d);
                        bool score_ok = true;
                        for (int64_t t = 0; t < c.T; ++t) {
                            const float f = ggml_lsa_page_quant_q(q.data() + t*d, d, bits, tau, q8.data());
                            for (int64_t b = 0; b < nbs; ++b) {
                                const float want = (float) ggml_lsa_page_dot_ref(ref.data() + b*nw, q8.data(), d, bits)*f;
                                score_ok = score_ok && std::memcmp(&want, &oc.score[t*nbs + b], sizeof(float)) == 0;
                            }
                        }
                        CHECK(score_ok, "CPU page scores != reference (d %lld bits %d T %lld)", (long long) d, bits, (long long) c.T);
                        CHECK(oc.sel_page == oc.sel_ref, "CPU fused page select != select over page scores (d %lld bits %d T %lld shared %d)",
                                (long long) d, bits, (long long) c.T, c.shared);
                        int64_t picked = 0;
                        for (float v : oc.sel_page) {
                            picked += v > 0.5f;
                        }
                        CHECK(picked > 0 || c.window + c.sinks >= n_kv, "empty pick");
                        if (gpu) {
                            const sel_out og = run_select(gpu, ref, q, d, np, B, bits, tau, c);
                            if (og.ok) {
                                CHECK(std::memcmp(og.score.data(), oc.score.data(), og.score.size()*sizeof(float)) == 0,
                                        "GPU page scores != CPU (d %lld bits %d T %lld)", (long long) d, bits, (long long) c.T);
                                CHECK(og.sel_page == oc.sel_page, "GPU page select != CPU (d %lld bits %d T %lld shared %d win %lld)",
                                        (long long) d, bits, (long long) c.T, c.shared, (long long) c.window);
                                CHECK(og.sel_ref == oc.sel_ref, "GPU plain select over page scores != CPU");
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// generic graph runner: inputs set from host vectors, outputs read back as F32 / I32 words

struct gin {
    ggml_tensor * t;
    const void *  data;
    size_t        size;
};

static bool run_graph(ggml_backend_t be, gctx & g, const std::vector<gin> & in, const std::vector<ggml_tensor *> & out,
        std::vector<std::vector<float>> & res) {
    for (ggml_tensor * o : out) {
        ggml_build_forward_expand(g.gf, o);
    }
    g.alloc(be);
    if (!supported(be, g.gf)) {
        ++g_fail;
        return false;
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

static bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
}

static std::vector<float> keys_drift(std::mt19937 & rng, int64_t d, int64_t n, float drift) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(d*n);
    for (int64_t r = 0; r < n; ++r) {
        for (int64_t i = 0; i < d; ++i) {
            x[r*d + i] = 0.8f*std::sin(0.37f*(float) i + drift*(float) r) + nd(rng);
        }
    }
    return rms_rows(x, d);
}

// cell positions with holes (positions run ahead of the cell index after every 1000 cells) and the [nb] first-cell copy
static void cell_positions(int64_t n, int64_t B, std::vector<float> & full, std::vector<float> & compact) {
    full.resize(n);
    for (int64_t i = 0; i < n; ++i) {
        full[i] = (float) (i + 37*(i/1000));
    }
    compact.resize((n + B - 1)/B);
    for (size_t b = 0; b < compact.size(); ++b) {
        compact[b] = full[b*B];
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// LLAMA_LSA_PAGE_SUM=256: 8 sub-pages of 16 rows, 4-bit codes; writer, score, select vs the reference, GPU == CPU

// sub-page writer of format fmt on a backend: full rebuild, or incremental writes as the rows arrive in chunks; rewrite:
// after the incremental pass the rows of the pages in rewrite are replaced by rows2 and only those pages are written again
// (a rollback / state restore that changes complete pages)
static std::vector<uint32_t> run_sub_writer(ggml_backend_t be, const std::vector<uint8_t> & rows, ggml_type type, int64_t n_kv,
        bool incremental, int fmt = GGML_LSA_SUB8_N, const std::vector<uint8_t> * rows2 = nullptr,
        const std::vector<int32_t> & rewrite = {}) {
    const int64_t d = GGML_LSA_SUB8_D, B = GGML_LSA_SUB8_N*GGML_LSA_SUB8_ROWS, np = n_kv/B;
    const int nw = ggml_lsa_sub_words(fmt), max_ids = 40;
    gctx g;
    ggml_tensor * tr  = ggml_new_tensor_2d(g.ctx, type, d, n_kv);
    ggml_tensor * ps  = ggml_lsa_sub_new(g.ctx, fmt, np, 1);
    ggml_tensor * ids = incremental ? ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, max_ids) : nullptr;
    ggml_tensor * w   = ggml_lsa_sub_write(g.ctx, ps, tr, ids, incremental ? 0 : np, fmt);
    ggml_build_forward_expand(g.gf, w);
    g.alloc(be);
    std::vector<uint32_t> out((size_t) nw*np, 0);
    if (!supported(be, g.gf)) {
        ++g_fail;
        return out;
    }
    ggml_backend_buffer_clear(g.buf, 0);
    const size_t rs = ggml_row_size(type, d);
    if (!incremental) {
        ggml_backend_tensor_set(tr, rows.data(), 0, rows.size());
        ggml_backend_graph_compute(be, g.gf);
    } else {
        static const int steps[] = { 3, 16, 1, 29, 8, 2, 31, 5 };
        int64_t c0 = 0;
        for (int s = 0; c0 < n_kv; ++s) {
            const int64_t c1 = std::min<int64_t>(n_kv, c0 + steps[s % 8]);
            ggml_backend_tensor_set(tr, rows.data() + c0*rs, c0*rs, (c1 - c0)*rs);
            std::vector<int32_t> id(max_ids, -1);
            for (int64_t c = c0; c < c1; ++c) {
                id[c - c0] = (int32_t) (c/B);
            }
            ggml_backend_tensor_set(ids, id.data(), 0, id.size()*sizeof(int32_t));
            ggml_backend_graph_compute(be, g.gf);
            c0 = c1;
        }
        if (rows2 && !rewrite.empty()) {
            std::vector<int32_t> id(max_ids, -1);
            for (size_t k = 0; k < rewrite.size(); ++k) {
                const int64_t p = rewrite[k];
                ggml_backend_tensor_set(tr, rows2->data() + p*B*rs, p*B*rs, B*rs);
                id[k] = (int32_t) p;
            }
            ggml_backend_tensor_set(ids, id.data(), 0, id.size()*sizeof(int32_t));
            ggml_backend_graph_compute(be, g.gf);
        }
    }
    ggml_backend_tensor_get(ps, out.data(), 0, out.size()*sizeof(uint32_t));
    return out;
}

static void test_sub8(ggml_backend_t cpu, ggml_backend_t gpu, std::mt19937 & rng) {
    const int64_t d = GGML_LSA_SUB8_D, B = 128, n_kv = 1280, np = n_kv/B, nw = GGML_LSA_SUB8_N*GGML_LSA_SUB8_W;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const std::vector<float> x = keys_drift(rng, d, n_kv, 0.011f);
    std::vector<uint32_t> ref8;
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        const std::vector<uint8_t> rows = to_type(x, type, d);
        std::vector<uint32_t> ref((size_t) nw*np);
        for (int64_t p = 0; p < np; ++p) {
            ggml_lsa_sub8_build_ref(rows.data(), ggml_row_size(type, d), type, p, ref.data() + p*nw);
        }
        for (ggml_backend_t be : { cpu, gpu }) {
            if (!be) {
                continue;
            }
            CHECK(run_sub_writer(be, rows, type, n_kv, false) == ref, "%s sub-page writer (full) != reference (%s)",
                    ggml_backend_name(be), ggml_type_name(type));
            CHECK(run_sub_writer(be, rows, type, n_kv, true) == ref, "%s sub-page writer (incremental) != reference (%s)",
                    ggml_backend_name(be), ggml_type_name(type));
        }
        if (type == GGML_TYPE_Q8_0) {
            ref8 = ref;
        }
    }
    // sub-page codes and the page best-of-8 dot: one sub-page equal to a page summary of its own 16 rows
    {
        std::vector<uint32_t> w(nw), pw(ggml_lsa_page_words(d, 4));
        ggml_lsa_sub8_build_ref((const uint8_t *) x.data(), d*sizeof(float), GGML_TYPE_F32, 3, w.data());
        for (int s = 0; s < GGML_LSA_SUB8_N; ++s) {
            ggml_lsa_page_build_ref((const uint8_t *) x.data(), d*sizeof(float), GGML_TYPE_F32, d, GGML_LSA_SUB8_ROWS,
                    3*GGML_LSA_SUB8_N + s, 4, pw.data());
            for (int64_t i = 0; i < d; ++i) { // other sum order: one step apart at most
                CHECK(std::abs(ggml_lsa_page_code(w.data() + s*GGML_LSA_SUB8_W, (int) i, 4) - ggml_lsa_page_code(pw.data(), (int) i, 4)) <= 1,
                        "sub-page %d channel %lld code != 16-row page code", s, (long long) i);
            }
        }
    }
    struct c_t { int64_t T, window, sinks, kb; int shared; bool compact; };
    static const c_t cases[] = {
        { 1, 0, 0, 3, 0, false }, { 4, 0, 0, 3, 0, true }, { 4, 300, 256, 2, 1, false }, { 4, 300, 256, 2, 1, true },
        { 8, 300, 256, 2, 2, true }, { 1, 300, 256, 100, 0, true },
    };
    for (const c_t & c : cases) {
        std::vector<float> q(d*c.T), cp, cpc, qp(c.T);
        for (auto & v : q) {
            v = 20.0f*nd(rng);
        }
        cell_positions(n_kv, B, cp, cpc);
        for (int64_t t = 0; t < c.T; ++t) {
            qp[t] = cp[n_kv - 1] + 1.0f + (float) (t - c.T + 1);
        }
        const std::vector<float> & pos = c.compact ? cpc : cp;
        std::vector<std::vector<float>> res[2];
        for (int bi = 0; bi < 2; ++bi) {
            ggml_backend_t be = bi ? gpu : cpu;
            if (!be) {
                continue;
            }
            gctx g;
            ggml_tensor * tq   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, d, c.T);
            ggml_tensor * ps   = ggml_lsa_sub8_new(g.ctx, np, 1);
            ggml_tensor * cpos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, (int64_t) pos.size());
            ggml_tensor * qpos = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1, c.T);
            ggml_tensor * S    = ggml_lsa_sub8_score(g.ctx, tq, ps, np, 2.0f);
            ggml_tensor * sa   = ggml_lsa_sub8_select(g.ctx, tq, ps, cpos, qpos, np, 2.0f, (int) c.window, (int) c.sinks, (int) c.kb, c.shared);
            ggml_tensor * sb   = ggml_lsa_block_select(g.ctx, S, cpos, qpos, (int) B, (int) c.window, (int) c.sinks, (int) c.kb, c.shared);
            run_graph(be, g, { { tq, q.data(), q.size()*4 }, { ps, ref8.data(), ref8.size()*4 }, { cpos, pos.data(), pos.size()*4 },
                    { qpos, qp.data(), qp.size()*4 } }, { S, sa, sb }, res[bi]);
        }
        if (res[0].size() != 3) {
            continue;
        }
        std::vector<int8_t> q8(d);
        bool score_ok = true;
        for (int64_t t = 0; t < c.T; ++t) {
            const float f = ggml_lsa_page_quant_q(q.data() + t*d, d, 4, 2.0f, q8.data());
            for (int64_t b = 0; b < np; ++b) {
                const float want = (float) ggml_lsa_sub8_dot_ref(ref8.data() + b*nw, q8.data())*f;
                score_ok = score_ok && std::memcmp(&want, &res[0][0][t*np + b], sizeof(float)) == 0;
            }
        }
        CHECK(score_ok, "CPU sub-page scores != reference (T %lld)", (long long) c.T);
        CHECK(res[0][1] == res[0][2], "CPU sub-page select != select over sub-page scores (T %lld shared %d)", (long long) c.T, c.shared);
        if (res[1].size() == 3) {
            CHECK(same_bits(res[1][0], res[0][0]), "GPU sub-page scores != CPU (T %lld)", (long long) c.T);
            CHECK(res[1][1] == res[0][1], "GPU sub-page select != CPU (T %lld shared %d compact %d)", (long long) c.T, c.shared, c.compact);
            CHECK(res[1][2] == res[0][2], "GPU select over sub-page scores != CPU (T %lld shared %d)", (long long) c.T, c.shared);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// LLAMA_LSA_PAGE_SUM=272 / 528: dual box (and hybrid) codes, bound guarantees, writer, z-max scores and picks, GPU == CPU

// smallest fp16 >= x (x > 0), by search over the positive finite values
static uint32_t f16_ru_search(float x) {
    uint32_t lo = 0, hi = 0x7c00u;
    while (lo < hi) {
        const uint32_t mid = (lo + hi)/2;
        if (mid < 0x7c00u && (double) ggml_lsa_page_h2f((uint16_t) mid) >= (double) x) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
}

static void test_box_codes(std::mt19937 & rng) {
    int64_t bad = 0;
    for (uint32_t h = 1; h < 0x7c00u; ++h) {
        const float x = ggml_lsa_page_h2f((uint16_t) h);
        bad += ggml_lsa_f32_to_f16_ru(x) != h;
        bad += ggml_lsa_f32_to_f16_ru(std::nextafter(x, INFINITY)) != h + 1;
        bad += ggml_lsa_f32_to_f16_ru(std::nextafter(x, 0.0f)) != h;
    }
    std::uniform_real_distribution<float> ud(-30.0f, 17.0f);
    for (int i = 0; i < 200000; ++i) {
        const float x = std::exp2(ud(rng));
        bad += ggml_lsa_f32_to_f16_ru(x) != f16_ru_search(x);
    }
    CHECK(bad == 0, "f32 -> f16 round-up: %lld mismatches", (long long) bad);
    bad = 0;
    for (int i = 0; i < 200000; ++i) {
        const float amax = i == 0 ? 0.0f : i == 1 ? 7.0f*ggml_lsa_page_h2f(0x3c01) : std::exp2(ud(rng) - 2.0f);
        const uint16_t h = ggml_lsa_box_scale(amax);
        const uint16_t r = ggml_lsa_f32_to_f16_ru(std::max(amax/7.0f, 1e-7f));
        bad += !(7.0f*ggml_lsa_page_h2f(h) >= amax) || h < r || h > r + 1;
    }
    CHECK(bad == 0, "box scale: %lld bound / tightness misses", (long long) bad);
    // codes: c*s <= x (lo) and c*s >= y (hi) for every value in range, the tightest code otherwise
    bad = 0;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < 200000; ++i) {
        const float s = ggml_lsa_page_h2f(ggml_lsa_box_scale(std::fabs(nd(rng))*4.0f + 1e-3f));
        const float x = std::max(-7.0f*s, std::min(7.0f*s, nd(rng)*3.0f*s));
        const int lo = (int) ggml_lsa_box_lo(x, s) - 8, hi = (int) ggml_lsa_box_hi(x, s) - 8;
        bad += !((double) lo*s <= x && (double) (lo + 1)*s > x) || !((double) hi*s >= x && (double) (hi - 1)*s < x);
    }
    CHECK(bad == 0, "box codes: %lld bound / tightness misses", (long long) bad);
}

// keys with outlier rows, an all-zero page and a constant page
static std::vector<float> box_keys(std::mt19937 & rng, int64_t n, float drift) {
    const int64_t d = GGML_LSA_SUB8_D, B = GGML_LSA_SUB8_N*GGML_LSA_SUB8_ROWS;
    std::vector<float> x = keys_drift(rng, d, n, drift);
    std::uniform_int_distribution<int64_t> ur(0, n - 1);
    for (int k = 0; k < 24; ++k) {
        const int64_t r = ur(rng);
        for (int64_t i = 0; i < d; ++i) {
            x[r*d + i] *= 25.0f;
        }
    }
    for (int64_t i = 1*B*d; i < 2*B*d; ++i) {
        x[i] = 0.0f;
    }
    for (int64_t i = 2*B*d; i < 3*B*d; ++i) {
        x[i] = 0.5f;
    }
    return x;
}

// zero channel and dot-product bound violations: per sub-page, lo*s <= x <= hi*s for every row and channel, and in exact
// arithmetic sum(q8 > 0 ? q8*hi : q8*lo)*s >= q8 . x for every row (the box upper bound)
static void box_bounds(const std::vector<uint8_t> & rows, ggml_type type, int64_t np, const uint32_t * ps, int nw, int box_off,
        std::mt19937 & rng, const char * name) {
    const int64_t d = GGML_LSA_SUB8_D, rs = (int64_t) ggml_row_size(type, d);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::vector<int8_t>> q8s(16, std::vector<int8_t>(d));
    for (auto & q8 : q8s) {
        std::vector<float> q(d);
        for (auto & v : q) {
            v = nd(rng);
        }
        ggml_lsa_page_quant_q(q.data(), d, 4, 1.0f, q8.data());
    }
    int64_t ch_bad = 0, dot_bad = 0, n_dot = 0;
    for (int64_t p = 0; p < np; ++p) {
        const uint32_t * w = ps + p*nw + box_off;
        for (int s = 0; s < GGML_LSA_BOX4_N; ++s) {
            const double sb = ggml_lsa_page_h2f((uint16_t) (w[s/2] >> (16*(s%2))));
            int lo[GGML_LSA_SUB8_D], hi[GGML_LSA_SUB8_D];
            for (int i = 0; i < d; ++i) {
                lo[i] = ggml_lsa_page_code(w + 4 + 16*s, i, 4);
                hi[i] = ggml_lsa_page_code(w + 12 + 16*s, i, 4);
            }
            std::vector<double> best(q8s.size(), -INFINITY);
            for (int r = 0; r < GGML_LSA_BOX4_ROWS; ++r) {
                const uint8_t * row = rows.data() + (p*GGML_LSA_BOX4_N*GGML_LSA_BOX4_ROWS + s*GGML_LSA_BOX4_ROWS + r)*rs;
                double xv[GGML_LSA_SUB8_D];
                for (int i = 0; i < d; ++i) {
                    float sc, v;
                    ggml_lsa_page_row_val(row, type, i, &sc, &v);
                    xv[i] = (double) sc*v;
                    ch_bad += !(lo[i]*sb <= xv[i] && hi[i]*sb >= xv[i]);
                }
                for (size_t k = 0; k < q8s.size(); ++k) {
                    double dot = 0.0;
                    for (int i = 0; i < d; ++i) {
                        dot += q8s[k][i]*xv[i];
                    }
                    best[k] = std::max(best[k], dot);
                }
            }
            for (size_t k = 0; k < q8s.size(); ++k) {
                int64_t iu = 0;
                for (int i = 0; i < d; ++i) {
                    iu += q8s[k][i] > 0 ? q8s[k][i]*hi[i] : q8s[k][i]*lo[i];
                }
                dot_bad += !((double) iu*sb >= best[k] - 1e-12*std::max(1.0, std::fabs(best[k]))); // double-rounding slack only
                ++n_dot;
            }
        }
    }
    CHECK(ch_bad == 0, "%s %s: %lld channel bound violations", name, ggml_type_name(type), (long long) ch_bad);
    CHECK(dot_bad == 0, "%s %s: %lld of %lld dot-product bound violations", name, ggml_type_name(type), (long long) dot_bad,
            (long long) n_dot);
}

// host z-max scores of the summary words against q (F32 [d, T]): cpos == nullptr = every page eligible
static std::vector<float> box_zmax_host(const std::vector<uint32_t> & words, int fmt, int64_t np, const std::vector<float> & q,
        int64_t T, float tau, const float * cpos, int64_t cps, const float * qpos, int B, int window, int sinks, int shared) {
    const int64_t d = GGML_LSA_SUB8_D, nw = ggml_lsa_sub_words(fmt);
    std::vector<float> c0(np*T), c1(np*T), out(np*T);
    std::vector<int8_t> q8(d);
    for (int64_t t = 0; t < T; ++t) {
        const float f = ggml_lsa_page_quant_q(q.data() + t*d, d, 4, tau, q8.data());
        for (int64_t b = 0; b < np; ++b) {
            ggml_lsa_sub_channels_ref(words.data() + b*nw, q8.data(), f, fmt, &c0[t*np + b], &c1[t*np + b]);
        }
    }
    ggml_lsa_zmax_ref(c0.data(), c1.data(), np, T, cpos, cps, qpos, B, window, sinks, shared, out.data());
    return out;
}

static void test_box(ggml_backend_t cpu, ggml_backend_t gpu, std::mt19937 & rng) {
    const int64_t d = GGML_LSA_SUB8_D, B = 128, n_kv = 1280, np = n_kv/B;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const std::vector<float> x  = box_keys(rng, n_kv, 0.011f);
    const std::vector<float> x2 = box_keys(rng, n_kv, 0.017f);
    for (int fmt : { (int) GGML_LSA_PAGE_FMT_BOX4, (int) GGML_LSA_PAGE_FMT_HYB }) {
        const int nw = ggml_lsa_sub_words(fmt);
        const int box_off = fmt == GGML_LSA_PAGE_FMT_HYB ? GGML_LSA_SUB8_N*GGML_LSA_SUB8_W : 0;
        const char * name = ggml_lsa_page_fmt_name(fmt);
        std::vector<uint32_t> ref8;
        for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
            const std::vector<uint8_t> rows = to_type(x, type, d), rows2 = to_type(x2, type, d);
            const size_t rs = ggml_row_size(type, d);
            std::vector<uint32_t> ref((size_t) nw*np), ref2;
            for (int64_t p = 0; p < np; ++p) {
                ggml_lsa_sub_build_ref(rows.data(), rs, type, p, fmt, ref.data() + p*nw);
            }
            box_bounds(rows, type, np, ref.data(), nw, box_off, rng, name);
            if (fmt == GGML_LSA_PAGE_FMT_HYB) {
                std::vector<uint32_t> c8((size_t) GGML_LSA_SUB8_N*GGML_LSA_SUB8_W);
                bool same = true;
                for (int64_t p = 0; p < np; ++p) {
                    ggml_lsa_sub8_build_ref(rows.data(), rs, type, p, c8.data());
                    same = same && std::equal(c8.begin(), c8.end(), ref.begin() + p*nw);
                }
                CHECK(same, "hybrid centroid words != 256 B sub-page summary (%s)", ggml_type_name(type));
            }
            const std::vector<int32_t> rewrite = { 2, 5, 9 };
            ref2 = ref;
            for (int32_t p : rewrite) {
                ggml_lsa_sub_build_ref(rows2.data(), rs, type, p, fmt, ref2.data() + p*nw);
            }
            for (ggml_backend_t be : { cpu, gpu }) {
                if (!be) {
                    continue;
                }
                CHECK(run_sub_writer(be, rows, type, n_kv, false, fmt) == ref, "%s %s writer (full) != reference (%s)",
                        ggml_backend_name(be), name, ggml_type_name(type));
                CHECK(run_sub_writer(be, rows, type, n_kv, true, fmt) == ref, "%s %s writer (incremental) != reference (%s)",
                        ggml_backend_name(be), name, ggml_type_name(type));
                CHECK(run_sub_writer(be, rows, type, n_kv, true, fmt, &rows2, rewrite) == ref2,
                        "%s %s writer (rewritten pages) != reference (%s)", ggml_backend_name(be), name, ggml_type_name(type));
            }
            if (type == GGML_TYPE_Q8_0) {
                ref8 = ref;
            }
        }
        struct c_t { int64_t T, window, sinks, kb; int shared; bool compact; };
        static const c_t cases[] = {
            { 1, 0, 0, 3, 0, false }, { 4, 0, 0, 3, 0, true }, { 4, 300, 256, 2, 1, false }, { 4, 300, 256, 2, 1, true },
            { 8, 300, 256, 2, 2, true }, { 1, 300, 256, 100, 0, true }, { 4, 300, 256, 3, 0, false }, { 1, 2000, 256, 2, 0, true },
        };
        for (const c_t & c : cases) {
            std::vector<float> q(d*c.T), cp, cpc, qp(c.T);
            for (auto & v : q) {
                v = 20.0f*nd(rng);
            }
            cell_positions(n_kv, B, cp, cpc);
            for (int64_t t = 0; t < c.T; ++t) {
                qp[t] = cp[n_kv - 1] + 1.0f + (float) (t - c.T + 1);
            }
            const std::vector<float> & pos = c.compact ? cpc : cp;
            const int64_t cps = c.compact ? 1 : B;
            const std::vector<float> h0 = box_zmax_host(ref8, fmt, np, q, c.T, 2.0f, nullptr, 0, nullptr, (int) B, 0, 0, 0);
            const std::vector<float> h1 = box_zmax_host(ref8, fmt, np, q, c.T, 2.0f, pos.data(), cps, qp.data(), (int) B,
                    (int) c.window, (int) c.sinks, 0);
            const std::vector<float> hs = box_zmax_host(ref8, fmt, np, q, c.T, 2.0f, pos.data(), cps, qp.data(), (int) B,
                    (int) c.window, (int) c.sinks, c.shared);
            std::vector<std::vector<float>> res[2];
            for (int bi = 0; bi < 2; ++bi) {
                ggml_backend_t be = bi ? gpu : cpu;
                if (!be) {
                    continue;
                }
                gctx g;
                ggml_tensor * tq   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, d, c.T);
                ggml_tensor * ps   = ggml_lsa_sub_new(g.ctx, fmt, np, 1);
                ggml_tensor * cpos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, (int64_t) pos.size());
                ggml_tensor * qpos = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1, c.T);
                ggml_tensor * Sh   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, np, c.T);
                ggml_tensor * S0   = ggml_lsa_sub_score(g.ctx, tq, ps, np, 2.0f, fmt, nullptr, nullptr, 0, 0, 0);
                ggml_tensor * S1   = ggml_lsa_sub_score(g.ctx, tq, ps, np, 2.0f, fmt, cpos, qpos, (int) c.window, (int) c.sinks, 0);
                ggml_tensor * sa   = ggml_lsa_sub_select(g.ctx, tq, ps, cpos, qpos, np, 2.0f, (int) c.window, (int) c.sinks,
                        (int) c.kb, c.shared, fmt);
                ggml_tensor * sb   = ggml_lsa_block_select(g.ctx, Sh, cpos, qpos, (int) B, (int) c.window, (int) c.sinks, (int) c.kb,
                        c.shared);
                // the unfused route: score node with the select's shared mode, then the select over those scores
                ggml_tensor * Ss   = ggml_lsa_sub_score(g.ctx, tq, ps, np, 2.0f, fmt, cpos, qpos, (int) c.window, (int) c.sinks, c.shared);
                ggml_tensor * sc   = ggml_lsa_block_select(g.ctx, Ss, cpos, qpos, (int) B, (int) c.window, (int) c.sinks, (int) c.kb,
                        c.shared);
                run_graph(be, g, { { tq, q.data(), q.size()*4 }, { ps, ref8.data(), ref8.size()*4 }, { cpos, pos.data(), pos.size()*4 },
                        { qpos, qp.data(), qp.size()*4 }, { Sh, hs.data(), hs.size()*4 } }, { S0, S1, sa, sb, Ss, sc }, res[bi]);
            }
            if (res[0].size() != 6) {
                continue;
            }
            CHECK(same_bits(res[0][4], hs), "CPU %s scores (shared %d) != z-max reference (T %lld)", name, c.shared, (long long) c.T);
            CHECK(res[0][5] == res[0][2], "CPU %s unfused select != fused select (T %lld shared %d)", name, (long long) c.T, c.shared);
            CHECK(same_bits(res[0][0], h0), "CPU %s scores != z-max reference (T %lld)", name, (long long) c.T);
            CHECK(same_bits(res[0][1], h1), "CPU %s scores (eligible pages) != z-max reference (T %lld)", name, (long long) c.T);
            CHECK(res[0][2] == res[0][3], "CPU %s select != select over z-max scores (T %lld shared %d)", name, (long long) c.T, c.shared);
            int64_t picked = 0;
            for (float v : res[0][2]) {
                picked += v > 0.5f;
            }
            CHECK(picked > 0 || c.window >= 2000, "%s select picked nothing (T %lld)", name, (long long) c.T);
            if (res[1].size() == 6) {
                CHECK(same_bits(res[1][4], res[0][4]), "GPU %s scores (shared %d) != CPU (T %lld)", name, c.shared, (long long) c.T);
                CHECK(res[1][5] == res[0][5], "GPU %s unfused select != CPU (T %lld shared %d)", name, (long long) c.T, c.shared);
                CHECK(same_bits(res[1][0], res[0][0]), "GPU %s scores != CPU (T %lld)", name, (long long) c.T);
                CHECK(same_bits(res[1][1], res[0][1]), "GPU %s scores (eligible pages) != CPU (T %lld)", name, (long long) c.T);
                CHECK(res[1][2] == res[0][2], "GPU %s select != CPU (T %lld shared %d compact %d)", name, (long long) c.T, c.shared,
                        c.compact);
                CHECK(res[1][3] == res[0][3], "GPU select over %s scores != CPU (T %lld shared %d)", name, (long long) c.T, c.shared);
            }
        }
        // the z-max reference against double statistics (population sd over every page)
        {
            const int64_t T = 3;
            std::vector<float> q(d*T);
            for (auto & v : q) {
                v = nd(rng);
            }
            const std::vector<float> z = box_zmax_host(ref8, fmt, np, q, T, 1.0f, nullptr, 0, nullptr, (int) B, 0, 0, 0);
            std::vector<int8_t> q8(d);
            double err = 0.0;
            for (int64_t t = 0; t < T; ++t) {
                const float f = ggml_lsa_page_quant_q(q.data() + t*d, d, 4, 1.0f, q8.data());
                std::vector<double> a(np), b(np);
                double ma = 0, mb = 0, va = 0, vb = 0;
                for (int64_t p = 0; p < np; ++p) {
                    float c0, c1;
                    ggml_lsa_sub_channels_ref(ref8.data() + p*nw, q8.data(), f, fmt, &c0, &c1);
                    a[p] = c0;
                    b[p] = c1;
                    ma += c0/np;
                    mb += c1/np;
                }
                for (int64_t p = 0; p < np; ++p) {
                    va += (a[p] - ma)*(a[p] - ma)/np;
                    vb += (b[p] - mb)*(b[p] - mb)/np;
                }
                for (int64_t p = 0; p < np; ++p) {
                    const double want = std::max((a[p] - ma)/(std::sqrt(va) + 1e-12), (b[p] - mb)/(std::sqrt(vb) + 1e-12));
                    err = std::max(err, std::fabs(want - z[t*np + p]));
                }
            }
            CHECK(err < 1e-4, "%s z-max reference off double statistics by %g", name, err);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// LLAMA_LSA_PAGE_RERANK: the op == stage 1 sub-page select of mult*kb, Q8 unit logsumexp, gated select of kb (CPU, same
// ops); GPU picks == CPU picks except swaps between near-equal candidates (the GPU logsumexp rounds differently)

// GPU picks == CPU picks up to near ties at the cutoff (score = ref, row sums for a shared pick): equal counts per row, no
// pick of one side below the worst pick of the other (a missed winner), the pages picked by one side only all within
// rounding of each other, and every GPU pick a stage-1 candidate (cand: CPU select of the candidates)
static int64_t rerank_near_tie_bad(const std::vector<float> & cpu, const std::vector<float> & gpu, const std::vector<float> & ref,
        const std::vector<float> & cand, int64_t n, int64_t T, bool shared_sum) {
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
            bad += g && cand[t*n + b] < 0.5f;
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

static void test_rerank(ggml_backend_t cpu, ggml_backend_t gpu, std::mt19937 & rng) {
    for (int fmt : { (int) GGML_LSA_SUB8_N, (int) GGML_LSA_PAGE_FMT_BOX4, (int) GGML_LSA_PAGE_FMT_HYB }) {
        const int64_t d = 64, B = 128, nw = ggml_lsa_sub_words(fmt);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        struct c_t { int64_t n_kv, T, window, sinks, kb; int shared, mult; bool compact, mask; };
        static const c_t cases[] = {
            { 2560, 1, 300, 256, 4, 0, 2, false, true }, { 2560, 4, 300, 256, 4, 0, 2, true, true },
            { 2560, 4, 700, 128, 3, 1, 2, true, true },  { 2560, 1, 300, 256, 4, 0, 1, true, false },
            { 3840, 4, 1000, 256, 6, 1, 3, false, false },
        };
        for (const c_t & c : cases) {
            const int64_t np = c.n_kv/B;
            const std::vector<float> x = keys_drift(rng, d, c.n_kv, 0.004f);
            const std::vector<uint8_t> rows = to_type(x, GGML_TYPE_Q8_0, d);
            std::vector<uint32_t> ps8((size_t) nw*np);
            for (int64_t p = 0; p < np; ++p) {
                ggml_lsa_sub_build_ref(rows.data(), ggml_row_size(GGML_TYPE_Q8_0, d), GGML_TYPE_Q8_0, p, fmt, ps8.data() + p*nw);
            }
            std::vector<float> q(d*c.T), cp, cpc, qp(c.T), cpu_pos;
            for (auto & v : q) {
                v = 4.0f*nd(rng);
            }
            cell_positions(c.n_kv, B, cp, cpc);
            for (int64_t t = 0; t < c.T; ++t) {
                qp[t] = cp[c.n_kv - 1] + 1.0f + (float) (t - c.T + 1);
            }
            std::vector<ggml_fp16_t> mk(c.n_kv*c.T);
            for (int64_t t = 0; t < c.T; ++t) {
                for (int64_t i = 0; i < c.n_kv; ++i) { // hidden cells: a stripe in page 5 and every 7th cell of page 9
                    const bool hid = c.mask && ((i >= 5*B + 20 && i < 5*B + 90) || (i/B == 9 && i % 7 == 0) || cp[i] > qp[t]);
                    mk[t*c.n_kv + i] = ggml_fp32_to_fp16(hid ? -INFINITY : 0.0f);
                }
            }
            const std::vector<float> & pos = c.compact ? cpc : cp;
            std::vector<std::vector<float>> res[2];
            for (int bi = 0; bi < 2; ++bi) {
                ggml_backend_t be = bi ? gpu : cpu;
                if (!be) {
                    continue;
                }
                gctx g;
                ggml_tensor * tq   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, d, c.T);
                ggml_tensor * ps   = ggml_lsa_sub_new(g.ctx, fmt, np, 1);
                ggml_tensor * idx  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q8_0, d, c.n_kv);
                ggml_tensor * cpos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, (int64_t) pos.size());
                ggml_tensor * cpb  = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, np);
                ggml_tensor * qpos = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1, c.T);
                ggml_tensor * mask = c.mask ? ggml_new_tensor_2d(g.ctx, GGML_TYPE_F16, c.n_kv, c.T) : nullptr;
                ggml_tensor * rr   = ggml_lsa_sub_rerank(g.ctx, tq, ps, idx, cpos, qpos, mask, np, 2.0f, (int) c.window, (int) c.sinks,
                        (int) c.kb, c.shared, c.mult, fmt);
                std::vector<gin> in = { { tq, q.data(), q.size()*4 }, { ps, ps8.data(), ps8.size()*4 }, { idx, rows.data(), rows.size() },
                    { cpos, pos.data(), pos.size()*4 }, { cpb, cpc.data(), cpc.size()*4 }, { qpos, qp.data(), qp.size()*4 } };
                if (mask) {
                    in.push_back({ mask, mk.data(), mk.size()*sizeof(ggml_fp16_t) });
                }
                std::vector<ggml_tensor *> out = { rr };
                if (bi == 0) {
                    ggml_tensor * m1 = ggml_lsa_sub_select(g.ctx, tq, ps, cpos, qpos, np, 2.0f, (int) c.window, (int) c.sinks,
                            (int) (c.mult*c.kb), c.shared, fmt);
                    ggml_tensor * ul = ggml_lsa_unit_lse(g.ctx, idx, tq, mask, (int) B, 2.0f);
                    ggml_tensor * s2 = ggml_lsa_block_select_cells_gated_ext(g.ctx, ul, nullptr, cpb, qpos, 1, 1.0f, (int) c.window,
                            (int) (c.sinks - B + 1), (int) c.kb, m1, 1, c.shared);
                    out.push_back(s2);
                    out.push_back(ul);
                    out.push_back(m1);
                }
                run_graph(be, g, in, out, res[bi]);
            }
            if (res[0].size() != 4) {
                continue;
            }
            CHECK(res[0][0] == res[0][1], "CPU rerank != %s select + Q8 logsumexp + gated select (n_kv %lld T %lld shared %d mult %d)",
                    ggml_lsa_page_fmt_name(fmt), (long long) c.n_kv, (long long) c.T, c.shared, c.mult);
            int64_t picked = 0;
            for (float v : res[0][0]) {
                picked += v > 0.5f;
            }
            CHECK(picked > 0, "rerank picked nothing");
            if (res[1].size() == 1) {
                int64_t swaps = 0;
                for (size_t i = 0; i < res[0][0].size(); ++i) {
                    swaps += (res[0][0][i] > 0.5f) != (res[1][0][i] > 0.5f);
                }
                const int64_t bad = rerank_near_tie_bad(res[0][0], res[1][0], res[0][2], res[0][3], np, c.T, c.shared == 1 && c.T > 1);
                CHECK(bad == 0, "GPU %s rerank != CPU beyond near-ties (n_kv %lld T %lld shared %d: %lld differing picks, %lld bad)",
                        ggml_lsa_page_fmt_name(fmt), (long long) c.n_kv, (long long) c.T, c.shared, (long long) swaps, (long long) bad);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// LLAMA_LSA_Q8_LSE: unit logsumexp over a Q8_0 index (F = 128, d = 64), CPU vs double, GPU vs CPU within float rounding

static void test_q8_lse(ggml_backend_t cpu, ggml_backend_t gpu, std::mt19937 & rng) {
    const int64_t d = 64, F = 128;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t T : { 1, 4 }) {
        const int64_t n_kv = 2048, nu = n_kv/F;
        const std::vector<float> x = keys_drift(rng, d, n_kv, 0.01f);
        const std::vector<uint8_t> rows = to_type(x, GGML_TYPE_Q8_0, d);
        std::vector<float> q(d*T);
        for (auto & v : q) {
            v = 3.0f*nd(rng);
        }
        std::vector<ggml_fp16_t> mk(n_kv*T);
        for (int64_t i = 0; i < n_kv*T; ++i) {
            const int64_t c = i % n_kv;
            mk[i] = ggml_fp32_to_fp16(c/F == 3 || (c/F == 6 && c % 3 == 0) ? -INFINITY : 0.0f);
        }
        std::vector<std::vector<float>> res[2];
        for (int bi = 0; bi < 2; ++bi) {
            ggml_backend_t be = bi ? gpu : cpu;
            if (!be) {
                continue;
            }
            gctx g;
            ggml_tensor * idx  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q8_0, d, n_kv);
            ggml_tensor * tq   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, d, T);
            ggml_tensor * mask = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F16, n_kv, T);
            ggml_tensor * ul   = ggml_lsa_unit_lse(g.ctx, idx, tq, mask, (int) F, 2.0f);
            run_graph(be, g, { { idx, rows.data(), rows.size() }, { tq, q.data(), q.size()*4 }, { mask, mk.data(), mk.size()*2 } },
                    { ul }, res[bi]);
        }
        if (res[0].size() != 1) {
            continue;
        }
        // double reference over the dequantized rows
        std::vector<float> deq(d*n_kv);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(rows.data(), deq.data(), d*n_kv);
        double worst = 0.0, worst_g = 0.0;
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t u = 0; u < nu; ++u) {
                double mx = -INFINITY, s = 0.0;
                std::vector<double> xs(F);
                for (int64_t j = 0; j < F; ++j) {
                    const int64_t c = u*F + j;
                    double dot = 0.0;
                    for (int64_t i = 0; i < d; ++i) {
                        dot += (double) deq[c*d + i]*q[t*d + i];
                    }
                    xs[j] = 2.0*dot + ggml_fp16_to_fp32(mk[t*n_kv + c]);
                    mx = std::max(mx, xs[j]);
                }
                for (double v : xs) {
                    s += mx == -INFINITY ? 0.0 : std::exp(v - mx);
                }
                const double want = mx == -INFINITY ? -INFINITY : mx + std::log(s);
                const float  got  = res[0][0][t*nu + u];
                if (want == -INFINITY) {
                    CHECK(got == -INFINITY, "CPU Q8 unit lse: hidden unit not -inf");
                } else {
                    CHECK(std::isfinite(got), "CPU Q8 unit lse: non-finite %g for a finite reference (unit %lld)", got, (long long) u);
                    worst = std::max(worst, std::fabs(got - want)/std::max(1.0, std::fabs(want)));
                }
                if (res[1].size() == 1) {
                    const float gg = res[1][0][t*nu + u];
                    if (want == -INFINITY) {
                        CHECK(gg == -INFINITY, "GPU Q8 unit lse: hidden unit not -inf");
                    } else {
                        CHECK(std::isfinite(gg), "GPU Q8 unit lse: non-finite %g for a finite reference (unit %lld)", gg, (long long) u);
                        worst_g = std::max(worst_g, std::fabs((double) gg - got)/std::max(1.0, std::fabs((double) got)));
                    }
                }
            }
        }
        CHECK(worst < 1e-5, "CPU Q8 unit lse vs double: rel err %.3g (T %lld)", worst, (long long) T);
        CHECK(worst_g < 1e-4, "GPU Q8 unit lse vs CPU: rel err %.3g (T %lld)", worst_g, (long long) T);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// LLAMA_LSA_REFINE_COLLAPSE: with F = B the two refine selects (kc, then ku gated by it) == one select of ku. Tie-heavy
// blocks (repeated block contents give exactly equal block scores), window edges inside blocks, shared 0/1/2, T 1/4,
// per-cell scores (B = 128) and unit scores (B = 1, sinks - 127, compact unit positions, the unit-op route)

static void test_collapse(ggml_backend_t cpu, ggml_backend_t gpu, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int unit = 0; unit < 2; ++unit) {
        for (int ties = 0; ties < 2; ++ties) {
            for (int64_t T : { 1, 4 }) {
                for (int shared : { 0, 1, 2 }) {
                    if (T == 1 && shared) {
                        continue;
                    }
                    for (int64_t window : { 300, 1000 }) {
                        const int64_t Bc = 128, n_kv = 6400, nbs = n_kv/Bc, sinks = 256;
                        const int64_t keep = (int64_t) (0.195*n_kv);
                        const int64_t ku = std::max<int64_t>(1, std::min<int64_t>(nbs, keep/Bc));
                        const int64_t kc = std::min<int64_t>(nbs, (int64_t) std::ceil(2.0*keep/Bc));
                        std::vector<float> cp, cpc, qp(T);
                        cell_positions(n_kv, Bc, cp, cpc);
                        for (int64_t t = 0; t < T; ++t) {
                            qp[t] = cp[n_kv - 1] + 1.0f + (float) (t - T + 1);
                        }
                        const int64_t ns = unit ? nbs : n_kv; // scores per row
                        std::vector<float> S(ns*T);
                        for (int64_t t = 0; t < T; ++t) {
                            for (int64_t i = 0; i < ns; ++i) {
                                const int64_t src = ties ? (unit ? i % 7 : (i/Bc % 6)*Bc + i % Bc) : i;
                                std::mt19937 r2((uint32_t) (src*131 + t*7 + 1));
                                std::normal_distribution<float> n2(0.0f, 1.0f);
                                S[t*ns + i] = ties ? std::round(4.0f*n2(r2))*0.25f : nd(rng);
                            }
                        }
                        std::vector<ggml_fp16_t> mk(n_kv*T);
                        for (int64_t t = 0; t < T; ++t) {
                            for (int64_t i = 0; i < n_kv; ++i) {
                                mk[t*n_kv + i] = ggml_fp32_to_fp16(cp[i] > qp[t] || (i/Bc == 11 && i % 5 == 0) ? -INFINITY : 0.0f);
                            }
                        }
                        const int B = unit ? 1 : (int) Bc;
                        const int sk = unit ? (int) (sinks - Bc + 1) : (int) sinks;
                        const std::vector<float> & pos = unit ? cpc : cp;
                        std::vector<std::vector<float>> res[2];
                        for (int bi = 0; bi < 2; ++bi) {
                            ggml_backend_t be = bi ? gpu : cpu;
                            if (!be) {
                                continue;
                            }
                            gctx g;
                            ggml_tensor * ts   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, ns, T);
                            ggml_tensor * mask = unit ? nullptr : ggml_new_tensor_2d(g.ctx, GGML_TYPE_F16, n_kv, T);
                            ggml_tensor * cpos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, (int64_t) pos.size());
                            ggml_tensor * cpb  = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, nbs);
                            ggml_tensor * qpos = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1, T);
                            const float tau = unit ? 1.0f : 2.0f;
                            ggml_tensor * s1 = ggml_lsa_block_select_cells(g.ctx, ts, mask, cpos, qpos, B, tau, (int) window, sk, (int) kc, shared);
                            ggml_tensor * s2 = ggml_lsa_block_select_cells_gated_ext(g.ctx, ts, mask, cpos, qpos, B, tau, (int) window, sk,
                                    (int) ku, s1, 1, shared);
                            ggml_tensor * s3 = ggml_lsa_block_select_cells(g.ctx, ts, mask, cpos, qpos, B, tau, (int) window, sk, (int) ku, shared);
                            ggml_tensor * s4 = ggml_lsa_block_select_cells(g.ctx, ts, mask, unit ? cpos : cpb, qpos, B, tau, (int) window, sk,
                                    (int) ku, shared);
                            std::vector<gin> in = { { ts, S.data(), S.size()*4 }, { cpos, pos.data(), pos.size()*4 },
                                { cpb, cpc.data(), cpc.size()*4 }, { qpos, qp.data(), qp.size()*4 } };
                            if (mask) {
                                in.push_back({ mask, mk.data(), mk.size()*2 });
                            }
                            run_graph(be, g, in, { s2, s3, s4 }, res[bi]);
                        }
                        if (res[0].size() != 3) {
                            continue;
                        }
                        CHECK(res[0][0] == res[0][1], "CPU collapse: two-stage != one select (unit %d ties %d T %lld shared %d window %lld)",
                                unit, ties, (long long) T, shared, (long long) window);
                        CHECK(res[0][1] == res[0][2], "CPU compact positions != per-cell positions (unit %d ties %d T %lld shared %d)",
                                unit, ties, (long long) T, shared);
                        if (res[1].size() == 3) {
                            CHECK(res[1][0] == res[1][1], "GPU collapse: two-stage != one select (unit %d ties %d T %lld shared %d window %lld)",
                                    unit, ties, (long long) T, shared, (long long) window);
                            CHECK(res[1][1] == res[0][1] || !unit, "GPU one select != CPU (unit %d ties %d T %lld shared %d)",
                                    unit, ties, (long long) T, shared);
                            CHECK(res[1][2] == res[1][1], "GPU compact positions != per-cell positions (unit %d ties %d T %lld shared %d)",
                                    unit, ties, (long long) T, shared);
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// compact cell positions ([nbs] first-cell copy) == per-cell positions: plain block select and page select

static void test_compact_cpos(ggml_backend_t cpu, ggml_backend_t gpu, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int64_t d = 64, B = 128, n_kv = 4096, nbs = n_kv/B, bits = 4;
    const std::vector<float> x = keys_drift(rng, d, n_kv, 0.01f);
    const std::vector<uint8_t> rows = to_type(x, GGML_TYPE_Q8_0, d);
    const int nw = ggml_lsa_page_words(d, bits);
    std::vector<uint32_t> ps((size_t) nw*nbs);
    for (int64_t p = 0; p < nbs; ++p) {
        ggml_lsa_page_build_ref(rows.data(), ggml_row_size(GGML_TYPE_Q8_0, d), GGML_TYPE_Q8_0, d, B, p, bits, ps.data() + p*nw);
    }
    for (int64_t T : { 1, 4 }) {
        for (int shared : { 0, 1, 2 }) {
            std::vector<float> cp, cpc, qp(T), S(nbs*T), q(d*T);
            cell_positions(n_kv, B, cp, cpc);
            for (int64_t t = 0; t < T; ++t) {
                qp[t] = cp[n_kv - 1] + 1.0f + (float) (t - T + 1);
            }
            for (auto & v : S) {
                v = nd(rng);
            }
            for (auto & v : q) {
                v = 10.0f*nd(rng);
            }
            std::vector<std::vector<float>> res[2];
            for (int bi = 0; bi < 2; ++bi) {
                ggml_backend_t be = bi ? gpu : cpu;
                if (!be) {
                    continue;
                }
                gctx g;
                ggml_tensor * ts   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, nbs, T);
                ggml_tensor * tq   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, d, T);
                ggml_tensor * tps  = ggml_lsa_page_new(g.ctx, d, bits, nbs, 1);
                ggml_tensor * cpos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, n_kv);
                ggml_tensor * cpb  = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, nbs);
                ggml_tensor * qpos = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1, T);
                std::vector<ggml_tensor *> out;
                for (ggml_tensor * c : { cpos, cpb }) {
                    out.push_back(ggml_lsa_block_select(g.ctx, ts, c, qpos, (int) B, 700, 256, 5, shared));
                    out.push_back(ggml_lsa_page_select(g.ctx, tq, tps, c, qpos, nbs, (int) B, bits, 2.0f, 700, 256, 5, shared));
                }
                run_graph(be, g, { { ts, S.data(), S.size()*4 }, { tq, q.data(), q.size()*4 }, { tps, ps.data(), ps.size()*4 },
                        { cpos, cp.data(), cp.size()*4 }, { cpb, cpc.data(), cpc.size()*4 }, { qpos, qp.data(), qp.size()*4 } }, out, res[bi]);
            }
            for (int bi = 0; bi < 2; ++bi) {
                if (res[bi].size() != 4) {
                    continue;
                }
                CHECK(res[bi][0] == res[bi][2], "%s block select: compact positions != per-cell (T %lld shared %d)", bi ? "GPU" : "CPU",
                        (long long) T, shared);
                CHECK(res[bi][1] == res[bi][3], "%s page select: compact positions != per-cell (T %lld shared %d)", bi ? "GPU" : "CPU",
                        (long long) T, shared);
                CHECK(bi == 0 || (res[1][0] == res[0][0] && res[1][1] == res[0][1]), "GPU compact-position picks != CPU (T %lld shared %d)",
                        (long long) T, shared);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// LLAMA_LSA_PAGE_SEAL write-on-seal ids

static void test_seal() {
    const int64_t B = 128, nb = 8;
    auto run = [&](std::vector<int64_t> rows, std::vector<uint8_t> & sealed) {
        std::vector<int32_t> blk(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            blk[i] = (int32_t) std::min<int64_t>(rows[i]/B, nb - 1);
        }
        llama_lsa_seal_ids(rows.data(), (int64_t) rows.size(), B, nb, sealed.data(), blk.data());
        return blk;
    };
    std::vector<uint8_t> sealed(nb, 0);
    // decode inside page 0: no id until its last row is written
    CHECK(run({ 5 }, sealed) == std::vector<int32_t>({ -1 }), "partial page emitted");
    CHECK(run({ 126 }, sealed) == std::vector<int32_t>({ -1 }) && !sealed[0], "partial page emitted or sealed");
    CHECK(run({ 127 }, sealed) == std::vector<int32_t>({ 0 }) && sealed[0], "sealing row did not emit");
    // a ubatch that crosses a page end: rows of the sealed page keep their id, rows of the new page -1
    CHECK(run({ 254, 255, 256, 257 }, sealed) == std::vector<int32_t>({ 1, 1, -1, -1 }) && sealed[1] && !sealed[2], "crossing ubatch");
    // the last row written first in the ubatch (rows out of order) still seals the page for every row of it
    CHECK(run({ 383, 300 }, sealed) == std::vector<int32_t>({ 2, 2 }), "out-of-order rows");
    // a sealed page rewritten (rollback, cell reuse) is re-emitted without its last row
    CHECK(run({ 10 }, sealed) == std::vector<int32_t>({ 0 }), "sealed page not re-emitted");
    // negative rows (unused) count as row 0, no seal
    CHECK(run({ -1 }, sealed) == std::vector<int32_t>({ 0 }), "negative row");
}

// llama_lsa_seal_state over the KV lifecycle: clear and re-append, suffix rollback, interior removal and refill, full
// rebuild (no seal past the written rows), rewrite of a sealed page; the sticky fragmented flag (interior seq_rm and
// seq_keep set it, a refill or rebuild keeps it, only reset clears it)
static void test_seal_state() {
    const int64_t B = 128, nb = 8;
    llama_lsa_seal_state st;
    auto ids = [&](const std::vector<int64_t> & rows) {
        std::vector<int32_t> blk(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            blk[i] = (int32_t) std::min<int64_t>(std::max<int64_t>(rows[i], 0)/B, nb - 1);
        }
        st.ids(rows.data(), (int64_t) rows.size(), B, nb, blk.data());
        return blk;
    };
    auto span = [](int64_t a, int64_t b) {
        std::vector<int64_t> r;
        for (int64_t i = a; i < b; ++i) {
            r.push_back(i);
        }
        return r;
    };
    auto rm = [&](int64_t a, int64_t b, int64_t used_end, bool keep = false) {
        std::vector<uint32_t> c;
        for (int64_t i = a; i < b; ++i) {
            c.push_back((uint32_t) i);
        }
        st.on_remove(c.data(), c.size(), used_end, B, keep);
    };
    auto sealed = [&](int64_t p) { return p < (int64_t) st.sealed.size() && st.sealed[p] != 0; };

    ids(span(0, 3*B));
    CHECK(sealed(0) && sealed(1) && sealed(2) && !sealed(3) && st.rows_end == 3*B, "three written pages not sealed");
    // clear: nothing sealed, a re-appended page is emitted only when its last row is written
    st.reset();
    CHECK(!sealed(0) && st.rows_end == 0 && !st.has_holes() && !st.fragmented, "reset kept state");
    CHECK(ids({ 5 }) == std::vector<int32_t>({ -1 }), "page emitted after a clear before it sealed");
    CHECK(ids(span(6, B)).back() == 0 && sealed(0), "re-appended page did not seal");
    ids(span(B, 3*B));
    // suffix rollback into page 2: it is partial again (no holes), re-appended rows do not emit until it seals
    rm(2*B + 10, 3*B, 2*B + 10);
    CHECK(!sealed(2) && sealed(1) && !st.has_holes() && st.rows_end == 2*B + 10, "suffix rollback");
    CHECK(!st.fragmented, "suffix rollback fragmented the stream");
    CHECK(ids({ 2*B + 10 }) == std::vector<int32_t>({ -1 }), "rolled-back page emitted before it sealed");
    CHECK(ids(span(2*B + 11, 3*B)).back() == 2 && sealed(2), "rolled-back page did not seal again");
    // interior removal in sealed page 1 below the used end: holes, and the stream is fragmented (LSA dense)
    rm(B + 5, B + 9, 3*B);
    CHECK(st.has_holes() && sealed(1), "interior removal left no hole");
    CHECK(st.fragmented, "interior removal did not fragment the stream");
    CHECK(ids({ B + 5 }) == std::vector<int32_t>({ 1 }) && st.has_holes(), "first refill of a hole page");
    {
        // the refills may hold newer positions than the rest of page 1 (out of order): holes clear, fragmented stays
        std::vector<int64_t> r = { B + 6, B + 7, B + 8 };
        std::vector<int32_t> blk = { 1, 1, 1 };
        CHECK(st.ids(r.data(), 3, B, nb, blk.data()) && !st.has_holes(), "refilled holes not cleared");
        CHECK(blk == std::vector<int32_t>({ 1, 1, 1 }), "refilled hole page not re-emitted");
        CHECK(st.fragmented, "refilling the holes cleared fragmented");
    }
    // rewrite of a sealed page re-emits it
    CHECK(ids({ 10 }) == std::vector<int32_t>({ 0 }), "rewritten sealed page not re-emitted");
    // index rebuild: the whole pages below the written rows only, not the padded tail of the rebuild
    st.unseal();
    st.on_rebuild(B, nb);
    CHECK(sealed(0) && sealed(1) && sealed(2) && !sealed(3) && !sealed(7), "rebuild sealed the wrong pages");
    ids(span(3*B, 3*B + 40));
    st.unseal();
    st.on_rebuild(B, nb);
    CHECK(sealed(2) && !sealed(3), "rebuild sealed a partial page");
    CHECK(st.fragmented, "an index rebuild (same cell layout) cleared fragmented");
    // removal at the used end is not a hole; a hole above a later rollback is dropped with it
    rm(3*B + 30, 3*B + 40, 3*B + 30);
    CHECK(!st.has_holes() && st.rows_end == 3*B + 30, "removal at the used end made a hole");
    rm(2*B + 5, 2*B + 6, 3*B + 30);
    CHECK(st.has_holes(), "interior hole not recorded");
    rm(2*B, 3*B + 30, 2*B);
    CHECK(!st.has_holes() && !sealed(2) && sealed(1), "rollback below a hole kept it");
    CHECK(st.fragmented, "rollback below the holes cleared fragmented");
    // clear drops holes
    rm(5, 6, 2*B);
    CHECK(st.has_holes(), "hole in page 0 not recorded");
    st.reset();
    CHECK(!st.has_holes() && !st.fragmented && st.rows_end == 0 && !sealed(0) && !sealed(1), "reset kept holes, seals or fragmented");
    // bookkeeping only (no write-on-seal): holes still clear on refill
    rm(5, 6, 0);
    CHECK(!st.fragmented, "removal from an empty stream fragmented it");
    ids(span(0, B));
    rm(5, 6, B);
    {
        const int64_t r = 5;
        CHECK(st.has_holes() && st.ids(&r, 1, B, nb, nullptr) && !st.has_holes() && st.fragmented, "bookkeeping-only refill");
    }
    // seq_keep removal: fragmented even when the freed cells lie at the used end (no hole); reset clears it
    st.reset();
    ids(span(0, 2*B));
    rm(2*B - 8, 2*B, 2*B - 8, true);
    CHECK(!st.has_holes() && st.fragmented, "seq_keep removal did not fragment the stream");
    st.reset();
    CHECK(!st.fragmented, "reset after seq_keep kept fragmented");
    rm(0, 0, 0, true);
    CHECK(!st.fragmented, "seq_keep that freed nothing fragmented the stream");
}

// a state restore (llama_lsa_seal_state::on_restore_cells, pos -1 = empty cell): a hole below the last live cell or a
// live position below an earlier one fragments the stream; free cells past the last live one, repeated positions and
// position gaps do not
static void test_seal_restore() {
    const int64_t n = 256;
    std::vector<int32_t> pos(n);
    std::iota(pos.begin(), pos.end(), 0);
    llama_lsa_seal_state st;
    CHECK(!st.on_restore_cells(pos.data(), n) && !st.fragmented, "contiguous restored positions 0..255 fragmented the stream");
    {
        std::vector<int32_t> p = pos;
        p.resize(n + 64, -1);
        CHECK(!st.on_restore_cells(p.data(), (int64_t) p.size()) && !st.fragmented, "free cells past the last live one fragmented");
        std::vector<int32_t> q(n);
        for (int64_t i = 0; i < n; ++i) {
            q[i] = (int32_t) (i < 64 ? i : 64 + 3*(i/4));
        }
        CHECK(!st.on_restore_cells(q.data(), n) && !st.fragmented, "repeated positions or a position gap fragmented");
    }
    {
        std::vector<int32_t> p = pos;
        p[100] = -1;
        CHECK(st.on_restore_cells(p.data(), n) && st.fragmented, "a hole below the last live cell did not fragment the stream");
        CHECK(!st.on_restore_cells(pos.data(), n) && st.fragmented, "a later contiguous restore cleared fragmented");
        st.reset();
        CHECK(!st.fragmented, "reset kept the restore's fragmented");
    }
    {
        std::vector<int32_t> p = pos;
        p[128] = 32768;
        p[129] = 129;
        CHECK(st.on_restore_cells(p.data(), n) && st.fragmented, "a refilled out-of-order cell did not fragment the stream");
        st.reset();
        p[0] = -1;
        CHECK(st.on_restore_cells(p.data(), 1) == false && !st.fragmented, "an empty stream fragmented");
    }
}

// LLAMA_LSA_ELIG=1 at a window edge (B 128, window 128, rows q 511 / 512, one pick per row): page 3 holds droppable cell
// 384 of row 1 only. The fused select reads the any-row stand-in positions, the unfused chain per-row eligibility
// (SHARED=0) or the same stand-in (SHARED=1). The route (llama_lsa_elig_fused_ok) must pick the per-row chain for
// unshared rows, so both routes agree: SHARED=0 [2, 1], SHARED=1 [3, 3]
static void test_elig_parity(ggml_backend_t cpu) {
    const int64_t B = 128, nbs = 5, n_kv = nbs*B, T = 2;
    const int window = 128, sinks = 0;
    const float qp[T] = { 511.0f, 512.0f };
    const float S[T*nbs] = { 0.0f, 1.0f, 5.0f, 9.0f, 7.0f,
                             0.0f, 9.0f, 5.0f, 3.0f, 20.0f };
    std::vector<float> D(nbs*T, 0.0f), cps(n_kv, 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t c = 0; c < n_kv; ++c) {
            D[t*nbs + c/B] += c <= qp[t] && qp[t] - c >= window && c >= sinks; // visible, outside window and sinks
        }
    }
    for (int64_t b = 0; b < nbs; ++b) {
        const bool any = D[b] > 0.0f || D[nbs + b] > 0.0f;
        cps[b*B] = any ? (float) (sinks - B + 1) : 1e9f; // the graph's stand-in (lsa_elig_pos)
    }
    CHECK(llama_lsa_elig_fused_ok(0, 1) && llama_lsa_elig_fused_ok(1, T) && llama_lsa_elig_fused_ok(2, T) &&
            !llama_lsa_elig_fused_ok(0, T), "llama_lsa_elig_fused_ok route");
    for (int shared : { 0, 1 }) {
        gctx g;
        ggml_tensor * ts   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, nbs, T);
        ggml_tensor * td   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, nbs, T);
        ggml_tensor * cpos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, n_kv);
        ggml_tensor * qpos = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1, T);
        ggml_tensor * fused = ggml_lsa_block_select(g.ctx, ts, cpos, qpos, (int) B, window, sinks, 1, shared);
        // the unfused chain of build_attn_lsa_mask_sb
        ggml_tensor * Sb = ts;
        if (shared == 0) {
            Sb = ggml_add(g.ctx, Sb, ggml_scale(g.ctx, ggml_step(g.ctx, ggml_scale_bias(g.ctx, td, -1.0f, 0.5f)), -1e30f));
        } else {
            ggml_tensor * St = ggml_sum_rows(g.ctx, ggml_cont(g.ctx, ggml_transpose(g.ctx, Sb)));
            Sb = ggml_repeat(g.ctx, ggml_reshape_2d(g.ctx, St, nbs, 1), Sb);
            ggml_tensor * bpos  = ggml_reshape_2d(g.ctx, ggml_cont(g.ctx, ggml_view_2d(g.ctx, cpos, 1, nbs, B*cpos->nb[0], 0)), nbs, 1);
            ggml_tensor * dq    = ggml_sub(g.ctx, ggml_repeat(g.ctx, bpos, Sb), qpos);
            ggml_tensor * inwin = ggml_step(g.ctx, ggml_scale_bias(g.ctx, dq, 1.0f, (float) window - 0.5f));
            ggml_tensor * insnk = ggml_step(g.ctx, ggml_scale_bias(g.ctx, bpos, -1.0f, (float) (sinks - B) + 0.5f));
            Sb = ggml_add(g.ctx, Sb, ggml_scale(g.ctx, ggml_add(g.ctx, inwin, insnk), -1e30f));
        }
        ggml_tensor * topb = ggml_top_k(g.ctx, Sb, 1);
        std::vector<std::vector<float>> res;
        if (!run_graph(cpu, g, { { ts, S, sizeof(S) }, { td, D.data(), D.size()*4 }, { cpos, cps.data(), cps.size()*4 },
                    { qpos, qp, sizeof(qp) } }, { fused, topb }, res)) {
            continue;
        }
        int32_t fw[T], uw[T];
        for (int64_t t = 0; t < T; ++t) {
            fw[t] = -1;
            for (int64_t b = 0; b < nbs; ++b) {
                fw[t] = res[0][t*nbs + b] > 0.5f && fw[t] < 0 ? (int32_t) b : fw[t];
            }
            std::memcpy(&uw[t], &res[1][t], sizeof(int32_t));
        }
        const int shmode = shared ? 1 : 0;
        const int32_t * rw = llama_lsa_elig_fused_ok(shmode, T) ? fw : uw;
        const int32_t want[2][T] = { { 2, 1 }, { 3, 3 } };
        CHECK(uw[0] == want[shared][0] && uw[1] == want[shared][1], "shared %d: unfused winners [%d, %d], want [%d, %d]", shared,
                uw[0], uw[1], want[shared][0], want[shared][1]);
        CHECK(rw[0] == uw[0] && rw[1] == uw[1], "shared %d: routed winners [%d, %d] != unfused [%d, %d]", shared, rw[0], rw[1], uw[0], uw[1]);
        if (shared) {
            CHECK(fw[0] == uw[0] && fw[1] == uw[1], "shared 1: fused winners [%d, %d] != unfused [%d, %d]", fw[0], fw[1], uw[0], uw[1]);
        } else {
            // the stand-in lets row 0 take page 3 (wholly in its window): the case the route avoids
            CHECK(fw[0] == 3 && fw[1] == 1, "shared 0: fused stand-in winners [%d, %d], want [3, 1] (case no longer discriminates)",
                    fw[0], fw[1]);
        }
    }
}

// z-max edge cases of ggml_lsa_zmax_ref (constant channels, no / one eligible page, non-finite values), and the CPU and
// GPU score ops on a page whose summary words are all ones (F16 NaN scales): no NaN out, GPU == CPU
static void test_zmax_edges(ggml_backend_t cpu, ggml_backend_t gpu, std::mt19937 & rng) {
    const int64_t n = 6;
    std::vector<float> out(n);
    auto finite_or_ninf = [](const std::vector<float> & v) {
        return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x) || x == -INFINITY; });
    };
    {
        const std::vector<float> a(n, 0.25f), b = { 0, 1, 2, 3, 4, 5 };
        ggml_lsa_zmax_ref(a.data(), b.data(), n, 1, nullptr, 0, nullptr, 128, 0, 0, 0, out.data());
        CHECK(finite_or_ninf(out) && out[0] == 0.0f && out[2] == 0.0f && out[3] > 0.0f && out[5] > out[4], "one constant channel");
        ggml_lsa_zmax_ref(a.data(), a.data(), n, 1, nullptr, 0, nullptr, 128, 0, 0, 0, out.data());
        CHECK(std::all_of(out.begin(), out.end(), [](float x) { return x == 0.0f; }), "two constant channels not 0");
    }
    {
        // positions 0, 128, ..., query at 640 with window 1000: no page eligible; window 600: page 0 only
        const std::vector<float> a = { 3, 1, 4, 1, 5, 9 }, b = { 2, 7, 1, 8, 2, 8 }, cp = { 0, 128, 256, 384, 512, 640 }, qp = { 640 };
        ggml_lsa_zmax_ref(a.data(), b.data(), n, 1, cp.data(), 1, qp.data(), 128, 1000, 0, 0, out.data());
        CHECK(finite_or_ninf(out), "no eligible page: non-finite score");
        ggml_lsa_zmax_ref(a.data(), b.data(), n, 1, cp.data(), 1, qp.data(), 128, 600, 0, 0, out.data());
        CHECK(finite_or_ninf(out) && out[0] == 0.0f, "one eligible page: z %g, want 0", out[0]);
    }
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        // the finite pages have exact float sums (mean 4 and 5, squared deviations 56 and 32): any sum order agrees
        const std::vector<float> a = { 3, 1, 4, 1, 5, 10 }, b = { 2, 7, 1, 8, 2, 6 };
        std::vector<float> a2 = a, b2 = b;
        a2[2] = nan;
        ggml_lsa_zmax_ref(a2.data(), b.data(), n, 1, nullptr, 0, nullptr, 128, 0, 0, 0, out.data());
        CHECK(finite_or_ninf(out) && std::isfinite(out[2]), "one NaN channel: page not scored by the other channel");
        a2[2] = INFINITY;
        b2[2] = nan;
        ggml_lsa_zmax_ref(a2.data(), b2.data(), n, 1, nullptr, 0, nullptr, 128, 0, 0, 0, out.data());
        CHECK(finite_or_ninf(out) && out[2] == -INFINITY, "both channels non-finite: page not -inf");
        // the statistics skip the page: the others score as over the five finite pages
        const std::vector<float> a5 = { 3, 1, 1, 5, 10 }, b5 = { 2, 7, 8, 2, 6 };
        std::vector<float> o5(5);
        ggml_lsa_zmax_ref(a5.data(), b5.data(), 5, 1, nullptr, 0, nullptr, 128, 0, 0, 0, o5.data());
        CHECK(out[0] == o5[0] && out[1] == o5[1] && out[3] == o5[2] && out[5] == o5[4], "non-finite page entered the statistics");
        // shared = 1 over two rows: a NaN in one row's channel drops the page from the shared statistics too
        std::vector<float> a8(2*n), b8(2*n), o8(2*n);
        for (int64_t i = 0; i < n; ++i) {
            a8[i] = a[i];
            a8[n + i] = 0.5f*a[i];
            b8[i] = b[i];
            b8[n + i] = 0.5f*b[i];
        }
        a8[n + 4] = nan;
        b8[n + 4] = nan;
        ggml_lsa_zmax_ref(a8.data(), b8.data(), n, 2, nullptr, 0, nullptr, 128, 0, 0, 1, o8.data());
        CHECK(finite_or_ninf(o8) && o8[4] == -INFINITY && o8[n] == 0.0f, "shared rows with a NaN page");
    }
    const int64_t d = GGML_LSA_SUB8_D, B = 128, n_kv = 1280, np = n_kv/B;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const std::vector<float> x = box_keys(rng, n_kv, 0.009f);
    const std::vector<uint8_t> rows = to_type(x, GGML_TYPE_Q8_0, d);
    for (int fmt : { (int) GGML_LSA_PAGE_FMT_BOX4, (int) GGML_LSA_PAGE_FMT_HYB }) {
        const int nw = ggml_lsa_sub_words(fmt);
        std::vector<uint32_t> ps((size_t) nw*np);
        for (int64_t p = 0; p < np; ++p) {
            ggml_lsa_sub_build_ref(rows.data(), ggml_row_size(GGML_TYPE_Q8_0, d), GGML_TYPE_Q8_0, p, fmt, ps.data() + p*nw);
        }
        std::fill(ps.begin() + 4*nw, ps.begin() + 5*nw, 0xffffffffu);
        for (int64_t T : { 1, 4 }) {
            for (int shared : { 0, 1 }) {
                if (T == 1 && shared) {
                    continue;
                }
                std::vector<float> q(d*T);
                for (auto & v : q) {
                    v = 5.0f*nd(rng);
                }
                std::vector<std::vector<float>> res[2];
                for (int bi = 0; bi < 2; ++bi) {
                    ggml_backend_t be = bi ? gpu : cpu;
                    if (!be) {
                        continue;
                    }
                    gctx g;
                    ggml_tensor * tq  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, d, T);
                    ggml_tensor * tps = ggml_lsa_sub_new(g.ctx, fmt, np, 1);
                    ggml_tensor * S   = ggml_lsa_sub_score(g.ctx, tq, tps, np, 2.0f, fmt, nullptr, nullptr, 0, 0, shared);
                    run_graph(be, g, { { tq, q.data(), q.size()*4 }, { tps, ps.data(), ps.size()*4 } }, { S }, res[bi]);
                }
                if (res[0].size() != 1) {
                    continue;
                }
                CHECK(finite_or_ninf(res[0][0]), "CPU %s scores with a NaN-scale page hold NaN (T %lld shared %d)",
                        ggml_lsa_page_fmt_name(fmt), (long long) T, shared);
                if (res[1].size() == 1) {
                    CHECK(same_bits(res[1][0], res[0][0]), "GPU %s scores with a NaN-scale page != CPU (T %lld shared %d)",
                            ggml_lsa_page_fmt_name(fmt), (long long) T, shared);
                }
            }
        }
    }
}

// LLAMA_LSA_RESIDENT_STICKY test mode on the compact page selects (256 / 272 / 528): the format id stays in
// GGML_LSA_PAGE_P_SUB next to the sticky params 10..12, the bonus moves the pick, GPU == CPU
static void test_page_sticky(ggml_backend_t cpu, ggml_backend_t gpu, std::mt19937 & rng) {
    const int64_t d = GGML_LSA_SUB8_D, B = 128, n_kv = 2560, np = n_kv/B, s0 = 320, records = (n_kv - s0)/128;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const std::vector<float> x = box_keys(rng, n_kv, 0.013f);
    const std::vector<uint8_t> rows = to_type(x, GGML_TYPE_Q8_0, d);
    std::vector<int32_t> tab(records), desc(GGML_SJKVARN_DESC_N_ENTRIES, 0);
    for (int64_t r = 0; r < records; ++r) {
        tab[r] = r % 3 == 0 ? (int32_t) (r/3) : -1;
    }
    desc[GGML_SJKVARN_DESC_S] = (int32_t) s0;
    desc[GGML_SJKVARN_DESC_B] = (int32_t) (s0 + records*128);
    desc[GGML_SJKVARN_DESC_G] = 128;
    std::vector<float> cp, cpc;
    cell_positions(n_kv, B, cp, cpc);
    for (int fmt : { (int) GGML_LSA_SUB8_N, (int) GGML_LSA_PAGE_FMT_BOX4, (int) GGML_LSA_PAGE_FMT_HYB }) {
        const int nw = ggml_lsa_sub_words(fmt);
        const char * name = ggml_lsa_page_fmt_name(fmt);
        std::vector<uint32_t> ps((size_t) nw*np);
        for (int64_t p = 0; p < np; ++p) {
            ggml_lsa_sub_build_ref(rows.data(), ggml_row_size(GGML_TYPE_Q8_0, d), GGML_TYPE_Q8_0, p, fmt, ps.data() + p*nw);
        }
        bool moved = false;
        for (int64_t T : { 1, 4 }) {
            for (int shared : { 0, 1 }) {
                if (T == 1 && shared) {
                    continue;
                }
                std::vector<float> q(d*T), qp(T);
                for (auto & v : q) {
                    v = 20.0f*nd(rng);
                }
                for (int64_t t = 0; t < T; ++t) {
                    qp[t] = cp[n_kv - 1] + 1.0f + (float) (t - T + 1);
                }
                std::vector<std::vector<float>> res[2];
                for (int bi = 0; bi < 2; ++bi) {
                    ggml_backend_t be = bi ? gpu : cpu;
                    if (!be) {
                        continue;
                    }
                    gctx g;
                    ggml_tensor * tq   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, d, T);
                    ggml_tensor * tps  = ggml_lsa_sub_new(g.ctx, fmt, np, 1);
                    ggml_tensor * cpos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, np);
                    ggml_tensor * qpos = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1, T);
                    ggml_tensor * ttab = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, records);
                    ggml_tensor * tdsc = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, GGML_SJKVARN_DESC_N_ENTRIES);
                    ggml_tensor * plain = ggml_lsa_sub_select(g.ctx, tq, tps, cpos, qpos, np, 2.0f, 300, 256, 3, shared, fmt);
                    ggml_tensor * stk   = ggml_lsa_sub_select(g.ctx, tq, tps, cpos, qpos, np, 2.0f, 300, 256, 3, shared, fmt);
                    const float   bonus = 1000.0f;
                    const int32_t one = 1;
                    memcpy((char *) stk->op_params + 10*sizeof(int32_t), &bonus, sizeof(bonus));
                    memcpy((char *) stk->op_params + 11*sizeof(int32_t), &one, sizeof(one));
                    memcpy((char *) stk->op_params + 12*sizeof(int32_t), &one, sizeof(one));
                    stk->src[7] = ttab;
                    stk->src[8] = tdsc;
                    CHECK(stk->op_params[GGML_LSA_PAGE_P_SUB] == fmt, "%s format id lost under the sticky params", name);
                    run_graph(be, g, { { tq, q.data(), q.size()*4 }, { tps, ps.data(), ps.size()*4 }, { cpos, cpc.data(), cpc.size()*4 },
                            { qpos, qp.data(), qp.size()*4 }, { ttab, tab.data(), tab.size()*4 }, { tdsc, desc.data(), desc.size()*4 } },
                            { plain, stk }, res[bi]);
                }
                if (res[0].size() != 2) {
                    continue;
                }
                moved = moved || res[0][0] != res[0][1];
                if (res[1].size() == 2) {
                    CHECK(res[1][0] == res[0][0], "GPU %s select != CPU (T %lld shared %d)", name, (long long) T, shared);
                    CHECK(res[1][1] == res[0][1], "GPU %s sticky select != CPU (T %lld shared %d)", name, (long long) T, shared);
                }
            }
        }
        CHECK(moved, "%s: the sticky bonus never changed the pick", name);
    }
}

// BLKLIST hands the attention one row's block list: with shared picks at T > 1 that row must hold every row's picks.
// Page p (position p*B) is in row 0's window (q = p*B + window - 1) and eligible for row 1 (q = p*B + window): the
// union of the rows (the graph's rows-OR chain) keeps row 1's pick of it in row 0
static void test_blklist_union(ggml_backend_t cpu, ggml_backend_t gpu, std::mt19937 & rng) {
    const int64_t B = 128, nbs = 32, T = 2, pg = 20;
    const int window = (int) (4*B);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> cp(nbs), qp = { (float) (pg*B + window - 1), (float) (pg*B + window) }, S(nbs*T);
    for (int64_t b = 0; b < nbs; ++b) {
        cp[b] = (float) (b*B);
    }
    for (auto & v : S) {
        v = nd(rng);
    }
    S[0*nbs + pg] = 10.0f;
    S[1*nbs + pg] = 10.0f;
    for (int shared : { 1, 2 }) {
        for (ggml_backend_t be : { cpu, gpu }) {
            if (!be) {
                continue;
            }
            gctx g;
            ggml_tensor * ts   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, nbs, T);
            ggml_tensor * cpos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, nbs);
            ggml_tensor * qpos = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1, T);
            ggml_tensor * sel  = ggml_lsa_block_select(g.ctx, ts, cpos, qpos, (int) B, window, 0, 3, shared);
            ggml_tensor * s01  = ggml_cont(g.ctx, ggml_transpose(g.ctx, sel));
            ggml_tensor * u    = ggml_reshape_2d(g.ctx, ggml_pool_1d(g.ctx, s01, GGML_OP_POOL_MAX, (int) T, (int) T, 0), nbs, 1);
            ggml_tensor * uni  = ggml_repeat(g.ctx, u, ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, nbs, T));
            std::vector<std::vector<float>> res;
            if (!run_graph(be, g, { { ts, S.data(), S.size()*4 }, { cpos, cp.data(), cp.size()*4 }, { qpos, qp.data(), qp.size()*4 } },
                    { sel, uni }, res)) {
                continue;
            }
            const std::vector<float> & s = res[0];
            const std::vector<float> & v = res[1];
            CHECK(s[1*nbs + pg] > 0.5f, "%s shared %d: row 1 did not pick the boundary page", ggml_backend_name(be), shared);
            bool sup = true;
            for (int64_t b = 0; b < nbs; ++b) {
                const bool any = s[b] > 0.5f || s[nbs + b] > 0.5f;
                sup = sup && (v[b] > 0.5f) == any && v[nbs + b] == v[b];
            }
            CHECK(sup && v[pg] > 0.5f, "%s shared %d: rows-OR != union of the rows (row 0 %s the boundary page)", ggml_backend_name(be),
                    shared, s[pg] > 0.5f ? "had" : "lacked");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// recall@k vs the exact per-cell ranker (block logsumexp of tau*score over the page's cells)

struct recall_acc {
    double sum = 0.0, mn = 1.0;
    int n = 0;
    void add(double r) { sum += r; mn = std::min(mn, r); ++n; }
};

static std::vector<int64_t> topk(const std::vector<double> & s, int64_t k) {
    std::vector<int64_t> id(s.size());
    std::iota(id.begin(), id.end(), 0);
    std::partial_sort(id.begin(), id.begin() + k, id.end(), [&](int64_t a, int64_t b) { return s[a] > s[b] || (s[a] == s[b] && a < b); });
    id.resize(k);
    return id;
}

// x: index keys [d, n] (n multiple of B), q: [d, T]; acc[0..3] = 16 B, 32 B, 64 B, float centroid
static void recall_eval(const std::vector<float> & x, const std::vector<float> & q, int64_t d, int64_t B, double keep,
        float tau, recall_acc acc[4]) {
    const int64_t n = (int64_t) x.size()/d, np = n/B, T = (int64_t) q.size()/d;
    const int64_t k = std::max<int64_t>(1, (int64_t) (keep*np));
    std::vector<std::vector<uint32_t>> words(3);
    const int bits_of[3] = { 2, 4, 8 };
    for (int m = 0; m < 3; ++m) {
        if (!ggml_lsa_page_dim_ok(d, bits_of[m])) {
            continue;
        }
        const int nw = ggml_lsa_page_words(d, bits_of[m]);
        words[m].resize((size_t) nw*np);
        for (int64_t p = 0; p < np; ++p) {
            ggml_lsa_page_build_ref((const uint8_t *) x.data(), d*sizeof(float), GGML_TYPE_F32, d, B, p, bits_of[m], words[m].data() + p*nw);
        }
    }
    std::vector<int8_t> q8(d);
    for (int64_t t = 0; t < T; ++t) {
        const float * qt = q.data() + t*d;
        std::vector<double> exact(np), cen(np);
        for (int64_t p = 0; p < np; ++p) {
            double mx = -INFINITY;
            std::vector<double> s(B);
            std::vector<double> mu(d, 0.0);
            for (int64_t r = 0; r < B; ++r) {
                double v = 0.0;
                for (int64_t i = 0; i < d; ++i) {
                    v += (double) qt[i]*x[(p*B + r)*d + i];
                    mu[i] += x[(p*B + r)*d + i];
                }
                s[r] = tau*v;
                mx = std::max(mx, s[r]);
            }
            double se = 0.0;
            for (double v : s) {
                se += std::exp(v - mx);
            }
            exact[p] = mx + std::log(se);
            double c = 0.0;
            for (int64_t i = 0; i < d; ++i) {
                c += qt[i]*mu[i];
            }
            cen[p] = c;
        }
        const auto ok = topk(exact, k);
        std::vector<char> in(np, 0);
        for (int64_t p : ok) {
            in[p] = 1;
        }
        auto rec = [&](const std::vector<double> & sc) {
            int64_t hit = 0;
            for (int64_t p : topk(sc, k)) {
                hit += in[p];
            }
            return (double) hit/k;
        };
        for (int m = 0; m < 3; ++m) {
            if (words[m].empty()) {
                continue;
            }
            const int nw = ggml_lsa_page_words(d, bits_of[m]);
            const float f = ggml_lsa_page_quant_q(qt, d, bits_of[m], tau, q8.data());
            std::vector<double> sc(np);
            for (int64_t p = 0; p < np; ++p) {
                sc[p] = (double) ggml_lsa_page_dot_ref(words[m].data() + p*nw, q8.data(), d, bits_of[m])*f;
            }
            acc[m].add(rec(sc));
        }
        acc[3].add(rec(cen));
    }
}

static void print_recall(const char * name, recall_acc acc[4]) {
    printf("  %-34s 16B %.3f (min %.3f)  32B %.3f (min %.3f)  64B %.3f (min %.3f)  f32 centroid %.3f\n", name,
            acc[0].sum/std::max(1, acc[0].n), acc[0].mn, acc[1].sum/std::max(1, acc[1].n), acc[1].mn,
            acc[2].sum/std::max(1, acc[2].n), acc[2].mn, acc[3].sum/std::max(1, acc[3].n));
}

static void test_recall(std::mt19937 & rng) {
    const int64_t d = 64, B = 128, np = 400, n = np*B;
    const float tau = 2.0f;
    const double keep = 0.195;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> pick;
    auto randn = [&](int64_t m) { std::vector<float> v(m); for (auto & e : v) { e = nd(rng); } return v; };
    printf("recall@k vs the exact per-cell ranker (keep %.1f%% of %lld pages, d %lld, tau %.0f):\n", 100*keep, (long long) np,
            (long long) d, tau);

    const int n_topics = 24;
    const auto topics = rms_rows(randn(d*n_topics), d);
    auto qfor = [&](int topic, float mix) {
        auto q = randn(d);
        for (int64_t i = 0; i < d; ++i) {
            q[i] = 18.0f*(mix*topics[topic*d + i] + (1.0f - mix)*q[i]); // |q| ~ 140, like the model's index queries
        }
        return q;
    };
    // clustered: every page is one topic plus cell noise
    {
        std::vector<float> x(d*n);
        for (int64_t p = 0; p < np; ++p) {
            const int tp = pick(rng) % n_topics;
            for (int64_t r = 0; r < B; ++r) {
                for (int64_t i = 0; i < d; ++i) {
                    x[(p*B + r)*d + i] = 0.6f*topics[tp*d + i] + 0.8f*nd(rng);
                }
            }
        }
        x = rms_rows(x, d);
        recall_acc acc[4];
        for (int t = 0; t < 8; ++t) {
            recall_eval(x, qfor(t, 0.7f), d, B, keep, tau, acc);
        }
        print_recall("clustered (1 topic/page)", acc);
        CHECK(acc[1].sum/acc[1].n > 0.5 && acc[2].sum/acc[2].n > 0.5, "clustered recall too low for 32/64 B");
    }
    // multimodal: every page mixes 3 topics, cell by cell
    {
        std::vector<float> x(d*n);
        for (int64_t p = 0; p < np; ++p) {
            const int tp[3] = { pick(rng) % n_topics, pick(rng) % n_topics, pick(rng) % n_topics };
            for (int64_t r = 0; r < B; ++r) {
                const int t = tp[pick(rng) % 3];
                for (int64_t i = 0; i < d; ++i) {
                    x[(p*B + r)*d + i] = 0.9f*topics[t*d + i] + 0.6f*nd(rng);
                }
            }
        }
        x = rms_rows(x, d);
        recall_acc acc[4];
        for (int t = 0; t < 8; ++t) {
            recall_eval(x, qfor(t, 0.7f), d, B, keep, tau, acc);
        }
        print_recall("multimodal (3 topics/page)", acc);
    }
    // needles in noise: a needle page has 32 on-topic cells, a needle cell is one on-topic cell in a noise page
    for (int cells : { 32, 1 }) {
        std::vector<float> x = rms_rows(randn(d*n), d);
        const int64_t needle = np/3;
        for (int64_t r = 0; r < cells; ++r) {
            for (int64_t i = 0; i < d; ++i) {
                x[(needle*B + r*(B/cells))*d + i] = topics[i]*8.0f;
            }
        }
        x = rms_rows(x, d);
        const auto q = qfor(0, 0.9f);
        int found[4] = { 0, 0, 0, 0 };
        const int64_t k = (int64_t) (keep*np);
        std::vector<int8_t> q8(d);
        for (int m = 0; m < 3; ++m) {
            const int bits = m == 0 ? 2 : m == 1 ? 4 : 8, nw = ggml_lsa_page_words(d, bits);
            std::vector<uint32_t> w((size_t) nw*np);
            for (int64_t p = 0; p < np; ++p) {
                ggml_lsa_page_build_ref((const uint8_t *) x.data(), d*sizeof(float), GGML_TYPE_F32, d, B, p, bits, w.data() + p*nw);
            }
            const float f = ggml_lsa_page_quant_q(q.data(), d, bits, tau, q8.data());
            std::vector<double> sc(np);
            for (int64_t p = 0; p < np; ++p) {
                sc[p] = (double) ggml_lsa_page_dot_ref(w.data() + p*nw, q8.data(), d, bits)*f;
            }
            for (int64_t p : topk(sc, k)) {
                found[m] += p == needle;
            }
        }
        recall_acc acc[4];
        recall_eval(x, q, d, B, keep, tau, acc);
        printf("  needle %s: picked by 16B %d 32B %d 64B %d; recall of the rest 16B %.3f 32B %.3f 64B %.3f\n",
                cells == 1 ? "cell (1 of 128)" : "page (32 of 128)", found[0], found[1], found[2], acc[0].sum, acc[1].sum, acc[2].sum);
        if (cells > 1) {
            CHECK(found[1] && found[2], "needle page missed by 32/64 B");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// config: off by default, opt-in values, flags that keep the shipped index cache

static void test_config() {
    static const char * vars[] = { "LLAMA_LSA_MODE", "LLAMA_LSA_IDX_CACHE", "LLAMA_LSA_BLOCK", "LLAMA_LSA_IDX_Q8",
        "LLAMA_LSA_PAGE_SUM", "LLAMA_LSA_BLOCK_SUM", "LLAMA_LSA_PER_HEAD", "LLAMA_LSA_RESIDENT", "LLAMA_LSA_RESIDENT_MIB",
        "LLAMA_LSA_WINDOW" };
    for (const char * v : vars) {
        unsetenv(v);
    }
    setenv("LLAMA_LSA_MODE", "key", 1);
    setenv("LLAMA_LSA_IDX_CACHE", "1", 1);
    setenv("LLAMA_LSA_BLOCK", "128", 1);
    setenv("LLAMA_LSA_IDX_Q8", "1", 1);
    {
        const llama_lsa_config c = llama_lsa_cfg_from_env();
        CHECK(c.page_sum == 0 && !c.block_sum && c.idx_q8, "unset: page_sum %d block_sum %d idx_q8 %d", c.page_sum, c.block_sum, c.idx_q8);
    }
    const struct { const char * v; int want; } vals[] = { { "0", 0 }, { "1", 32 }, { "16", 16 }, { "32", 32 }, { "64", 64 }, { "7", 0 } };
    for (const auto & e : vals) {
        setenv("LLAMA_LSA_PAGE_SUM", e.v, 1);
        const llama_lsa_config c = llama_lsa_cfg_from_env();
        CHECK(c.page_sum == e.want, "PAGE_SUM=%s gave %d", e.v, c.page_sum);
        CHECK(c.block_sum == (e.want != 0) && c.idx_q8, "PAGE_SUM=%s block_sum %d idx_q8 %d", e.v, c.block_sum, c.idx_q8);
    }
    {
        setenv("LLAMA_LSA_PAGE_SUM", "256", 1);
        const llama_lsa_config c = llama_lsa_cfg_from_env();
        CHECK(c.page_sum == 256 && c.page_rerank == 2, "PAGE_SUM=256 gave %d rerank %lld", c.page_sum, (long long) c.page_rerank);
        setenv("LLAMA_LSA_PAGE_RERANK", "0", 1);
        CHECK(llama_lsa_cfg_from_env().page_rerank == 0, "PAGE_RERANK=0 not honored");
        unsetenv("LLAMA_LSA_PAGE_RERANK");
        for (const char * v : { "272", "528" }) {
            setenv("LLAMA_LSA_PAGE_SUM", v, 1);
            const llama_lsa_config b = llama_lsa_cfg_from_env();
            CHECK(b.page_sum == atoi(v) && b.block_sum && b.page_rerank == 2 && ggml_lsa_page_sum_fmt(b.page_sum) != 0,
                    "PAGE_SUM=%s gave %d rerank %lld", v, b.page_sum, (long long) b.page_rerank);
        }
        CHECK(ggml_lsa_sub_words(ggml_lsa_page_sum_fmt(272))*4 == 272 && ggml_lsa_sub_words(ggml_lsa_page_sum_fmt(528))*4 == 528 &&
                ggml_lsa_sub_words(ggml_lsa_page_sum_fmt(256))*4 == 256, "summary sizes != 256 / 272 / 528 bytes");
        setenv("LLAMA_LSA_PAGE_SUM", "32", 1);
        CHECK(llama_lsa_cfg_from_env().page_rerank == 0, "PAGE_RERANK must stay off without PAGE_SUM=256/272/528");
        setenv("LLAMA_LSA_BLOCK", "64", 1);
        setenv("LLAMA_LSA_PAGE_SUM", "256", 1);
        CHECK(llama_lsa_cfg_from_env().page_sum == 0, "PAGE_SUM=256 needs BLOCK=128");
        setenv("LLAMA_LSA_PAGE_SUM", "272", 1);
        CHECK(llama_lsa_cfg_from_env().page_sum == 0, "PAGE_SUM=272 needs BLOCK=128");
        setenv("LLAMA_LSA_PAGE_SUM", "528", 1);
        CHECK(llama_lsa_cfg_from_env().page_sum == 0, "PAGE_SUM=528 needs BLOCK=128");
        setenv("LLAMA_LSA_BLOCK", "128", 1);
        // a window shorter than one page: rollback + one append could expose a partly rewritten page, summaries off
        setenv("LLAMA_LSA_PAGE_SUM", "256", 1);
        setenv("LLAMA_LSA_WINDOW", "32", 1);
        {
            const llama_lsa_config w = llama_lsa_cfg_from_env();
            CHECK(w.page_sum == 0 && w.page_rerank == 0, "PAGE_SUM=256 with WINDOW=32 < BLOCK=128 gave %d rerank %lld", w.page_sum,
                    (long long) w.page_rerank);
        }
        setenv("LLAMA_LSA_PAGE_SUM", "32", 1);
        CHECK(llama_lsa_cfg_from_env().page_sum == 0, "PAGE_SUM=32 with WINDOW=32 < BLOCK=128 not refused");
        setenv("LLAMA_LSA_WINDOW", "128", 1);
        setenv("LLAMA_LSA_PAGE_SUM", "256", 1);
        CHECK(llama_lsa_cfg_from_env().page_sum == 256, "PAGE_SUM=256 with WINDOW == BLOCK refused");
        unsetenv("LLAMA_LSA_WINDOW");
    }
    {   // default-on fast paths and their rollbacks; Q8 logsumexp opt-in
        unsetenv("LLAMA_DEFAULTS");
        const llama_lsa_config c = llama_lsa_cfg_from_env();
        CHECK(!c.refine_collapse && !c.compact_cpos && !c.q8_lse, "defaults: collapse %d compact %d q8_lse %d", c.refine_collapse,
                c.compact_cpos, c.q8_lse);
        setenv("LLAMA_DEFAULTS", "legacy", 1);
        const llama_lsa_config l = llama_lsa_cfg_from_env();
        CHECK(!l.refine_collapse && !l.compact_cpos, "legacy: collapse %d compact %d", l.refine_collapse, l.compact_cpos);
        unsetenv("LLAMA_DEFAULTS");
        setenv("LLAMA_LSA_REFINE_COLLAPSE", "0", 1);
        setenv("LLAMA_LSA_Q8_LSE", "1", 1);
        const llama_lsa_config o = llama_lsa_cfg_from_env();
        CHECK(!o.refine_collapse && o.q8_lse, "REFINE_COLLAPSE=0 / Q8_LSE=1 not honored");
        unsetenv("LLAMA_LSA_REFINE_COLLAPSE");
        unsetenv("LLAMA_LSA_Q8_LSE");
    }
    setenv("LLAMA_LSA_PAGE_SUM", "1", 1);
    unsetenv("LLAMA_LSA_BLOCK");
    CHECK(llama_lsa_cfg_from_env().page_sum == 0, "PAGE_SUM without BLOCK must stay off");
    for (const char * v : vars) {
        unsetenv(v);
    }
}

// ---------------------------------------------------------------------------------------------------------------------

static std::vector<float> read_f32(const std::string & path) {
    std::vector<float> v;
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        return v;
    }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    v.resize(n/sizeof(float));
    if (fread(v.data(), sizeof(float), v.size(), f) != v.size()) {
        v.clear();
    }
    fclose(f);
    return v;
}

static int recall_dump(const std::string & pfx, int64_t d) {
    auto x = read_f32(pfx + ".idx.f32");
    auto q = read_f32(pfx + ".qi.f32");
    if (x.empty() || q.empty() || x.size() % d || q.size() % d) {
        fprintf(stderr, "cannot read %s.idx.f32 / %s.qi.f32 as F32 [%lld, n]\n", pfx.c_str(), pfx.c_str(), (long long) d);
        return 1;
    }
    const int64_t B = 128;
    x.resize((x.size()/d/B)*B*d); // whole pages
    for (double keep : { 0.10, 0.195, 0.25 }) {
        recall_acc acc[4];
        recall_eval(x, q, d, B, keep, 2.0f, acc);
        char name[64];
        snprintf(name, sizeof(name), "%s keep %.3f", pfx.substr(pfx.find_last_of('/') + 1).c_str(), keep);
        print_recall(name, acc);
    }
    return 0;
}

int main(int argc, char ** argv) {
    // --test (default): every check, GPU vs CPU when a GPU backend is present, recall
    // --cpu-only: CPU backend only (no GPU backend is created), no recall
    // --parity-only: the checks without recall, plus the CUDA select-variant sweep (prefilter, shared-once, wide CTAs)
    std::string mode = "--test", pfx;
    int64_t d = 64;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--test" || a == "--bench" || a == "--cpu-only" || a == "--parity-only") {
            mode = a;
        } else if (a == "--recall-dump" && i + 1 < argc) {
            mode = a;
            pfx = argv[++i];
        } else if (a == "--d" && i + 1 < argc) {
            d = atoll(argv[++i]);
        }
    }
    if (mode == "--bench") {
#ifdef LSA_PAGE_SUM_CUDA
        return lsa_page_bench_cuda(argc, argv);
#else
        fprintf(stderr, "--bench needs a CUDA build\n");
        return 77;
#endif
    }
    if (mode == "--recall-dump") {
        return recall_dump(pfx, d);
    }
    const bool cpu_only = mode == "--cpu-only" || getenv("LSA_PAGE_SUM_NO_GPU");

    // the select variants are switched per run below: no CUDA graph may replay an older one
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    if (!cpu_only) {
        ggml_backend_load_all();
    }
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t cpu = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    ggml_backend_t gpu = cpu_only ? nullptr : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    GGML_ASSERT(cpu);
    printf("backends: %s%s%s\n", ggml_backend_name(cpu), gpu ? " + " : " (no GPU: CPU-only checks)", gpu ? ggml_backend_name(gpu) : "");
    std::mt19937 rng(1234);

    auto step = [&](const char * name, const std::function<void()> & fn) {
        const int f0 = g_fail;
        fn();
        printf("%-58s %s\n", name, g_fail == f0 ? "ok" : "FAIL");
        fflush(stdout);
    };
    step("codec", [&] { test_codec(); });
    step("reference build vs double centroid", [&] { test_build_vs_double(rng); });
    step("config (defaults, opt-in values, legacy rollback)", [&] { test_config(); });
    step("write-on-seal page ids", [&] { test_seal(); });
    step("page summary seal state (clear, rollback, holes, rebuild)", [&] { test_seal_state(); });
    step("page summary seal state after a restore (holes, order)", [&] { test_seal_restore(); });
    step("ELIG=1 fused vs unfused route (SHARED=0/1, T 2)", [&] { test_elig_parity(cpu); });
    step(gpu ? "writer, scores, picks, GPU == CPU" : "writer full/incremental, scores, picks", [&] { test_ops(cpu, gpu, rng); });
    step(gpu ? "sub-page summaries (256), GPU == CPU" : "sub-page summaries (256)", [&] { test_sub8(cpu, gpu, rng); });
    step("dual-box codes, fp16 round-up scale", [&] { test_box_codes(rng); });
    step(gpu ? "dual-box 272 / hybrid 528 summaries, GPU == CPU" : "dual-box 272 / hybrid 528 summaries", [&] { test_box(cpu, gpu, rng); });
    step(gpu ? "z-max edge cases (constant, eligible, NaN), GPU == CPU" : "z-max edge cases (constant, eligible, NaN)",
            [&] { test_zmax_edges(cpu, gpu, rng); });
    step(gpu ? "sticky bonus on 256/272/528 selects, GPU == CPU" : "sticky bonus on 256/272/528 selects", [&] { test_page_sticky(cpu, gpu, rng); });
    step("block list rows-OR at a window boundary", [&] { test_blklist_union(cpu, gpu, rng); });
    step(gpu ? "summary rerank (256/272/528), GPU vs CPU" : "summary rerank (256/272/528) == stage ops", [&] { test_rerank(cpu, gpu, rng); });
    step(gpu ? "Q8 unit logsumexp, GPU vs CPU" : "Q8 unit logsumexp vs double", [&] { test_q8_lse(cpu, gpu, rng); });
    step("refine collapse (two selects == one)", [&] { test_collapse(cpu, gpu, rng); });
    step("compact cell positions == per-cell", [&] { test_compact_cpos(cpu, gpu, rng); });
#ifdef LSA_PAGE_SUM_CUDA
    if (gpu && mode != "--cpu-only") {
        step("CUDA select variants (fast/wide/shared-once/prefilter/graph)", [&] { g_fail += lsa_sel_parity_cuda(cpu, gpu); });
    }
#endif
    if (mode == "--test") {
        test_recall(rng);
    }

    if (gpu) {
        ggml_backend_free(gpu);
    }
    ggml_backend_free(cpu);
    printf("%s (%d failures)\n", g_fail ? "FAILED" : "PASSED", g_fail);
    return g_fail ? 1 : 0;
}
