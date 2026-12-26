// CUDA test for the fused lightning indexer -> top-k pipeline (GGML_CUDA_SPARSE_PRETHRESH, sm_80..sm_89).
//
// --mode parity (default), per case:
//   - the fused top-k equals an exact host top-k over the fused scorer's own scores (dumped into the indexer tensor)
//   - forcing every row through the exact fallback (underflow, then overflow) gives the same indices
//   - the indices agree with the unfused path (=0) up to swaps that the score difference of the two scorers explains;
//     for 4-head Q8_0 / Q4_0 keys at D 128 (F16 or [lo, hi) mask, 8+ tokens) the scores must match the unfused int8 scorer
//     bit for bit and the indices must match its hinted top-k exactly
//   - the top-k is built with the radix hint as in the model graphs (=0 then takes the batched histogram top-k); the same
//     case without the hint gives the same fused indices and is compared with the unhinted =0 top-k as well
//   - =2 (runtime check) gives the same indices
//   - the scheduler gives the score matrix no memory when fused, and that elided path gives the same indices
//   - one fused run captured into a CUDA graph and replayed gives the same indices
// Cases the fused path must decline (below the n_tokens floor, rotated pool outside D 128 with 4/16 heads, n_kv below the
// floor) check that =1 leaves the unfused results unchanged and the scheduler still allocates the score matrix.
// --mode bench: causal prefill sweep (K 2048, [lo, hi) mask, hinted top-k) of unfused vs fused time, compute buffer,
// survivor ratio, fallback rows and agreement, the n_kv where the fused path starts to win per shape, then a reserve-only
// compute buffer comparison at n_kv 262144 x 2048 tokens.
// The top-k env of the model presets (GGML_CUDA_TOPK_SELECT / _HIST_DIRECT / _TIE_KEY = 1) is set unless already set.
//
// Exits 77 when the CUDA backend or an sm_80..sm_89 device is not available.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-top-k-mr.h"
#include "../ggml/src/ggml-cuda/topk-hist-direct-common.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace {

typedef void (*spt_set_test_t)(int, int, int);
typedef void (*spt_get_stats_t)(int, uint64_t *, int);
typedef int  (*spt_capture_test_t)(ggml_backend_t, ggml_tensor *, int);
typedef int  (*spt_device_ok_t)(int);
typedef int  (*spt_min_tok_t)(int);
typedef int  (*spt_min_kv_t)(int, int, int, int, int);

struct spt_api {
    spt_set_test_t     set_test     = nullptr;
    spt_get_stats_t    get_stats    = nullptr;
    spt_capture_test_t capture_test = nullptr;
    spt_device_ok_t    device_ok    = nullptr;
    spt_min_tok_t      min_tok      = nullptr;
    spt_min_kv_t       min_kv       = nullptr;
};

enum dist_t { DIST_GAUSS, DIST_TIES, DIST_SPIKE, DIST_RAMP, DIST_FEW, DIST_LARGE };

const char * dist_name(const dist_t d) {
    switch (d) {
        case DIST_GAUSS: return "gauss";
        case DIST_TIES:  return "ties";
        case DIST_SPIKE: return "spike";
        case DIST_RAMP:  return "ramp";
        case DIST_FEW:   return "few-valid";
        case DIST_LARGE: return "large";
    }
    return "?";
}

// mask: 0 = F16 [n_kv, n_tok], 2 = I32 [lo, hi), 4 = I32 [lo0, hi0) U [lo1, hi1)
struct test_case {
    int       D;
    int       NH;
    int       n_tok;
    int       ns;
    int64_t   n_kv;
    int       K;
    ggml_type kt;
    int       mask;
    bool      rot;
    dist_t    dist;
    bool      hint = true;
};

std::string case_name(const test_case & c) {
    char buf[256];
    snprintf(buf, sizeof(buf), "D%d NH%d tok%d ns%d n_kv%lld K%d %s mask%s%s %s%s", c.D, c.NH, c.n_tok, c.ns, (long long) c.n_kv,
            c.K, ggml_type_name(c.kt), c.mask == 0 ? "F16" : (c.mask == 2 ? "I32x2" : "I32x4"), c.rot ? " rot" : "", dist_name(c.dist),
            c.hint ? "" : " unhinted");
    return buf;
}

struct host_data {
    std::vector<float>   q;
    std::vector<float>   w;
    std::vector<uint8_t> k;
    std::vector<uint8_t> m;
};

// valid keys of token t: [0, hi)
int64_t causal_hi(const test_case & c, const int t) {
    if (c.dist == DIST_FEW) {
        return (std::min)(c.n_kv, (int64_t) (c.K/2 + t + 1));
    }
    return c.n_kv - c.n_tok + t + 1;
}

void gen_data(const test_case & c, const uint64_t seed, host_data & d) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float>       nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    d.q.resize((size_t) c.D*c.NH*c.n_tok*c.ns);
    for (float & v : d.q) {
        v = nd(rng);
    }
    d.w.resize((size_t) c.NH*c.n_tok*c.ns);
    for (float & v : d.w) {
        v = 0.05f + 0.95f*ud(rng);
    }

    const int64_t n_rows = c.n_kv*c.ns;
    std::vector<float> kf((size_t) c.D*n_rows);
    if (c.dist == DIST_TIES) {
        std::vector<float> base((size_t) 4*c.D);
        for (float & v : base) {
            v = nd(rng);
        }
        for (int64_t r = 0; r < n_rows; ++r) {
            const int b = (int) (rng() % 4);
            memcpy(kf.data() + (size_t) r*c.D, base.data() + (size_t) b*c.D, (size_t) c.D*sizeof(float));
        }
    } else {
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t pos   = r % c.n_kv;
            float         scale = 1.0f;
            if (c.dist == DIST_RAMP) {
                scale = 0.25f + 2.0f*(float) pos/(float) c.n_kv;
            } else if (c.dist == DIST_SPIKE && pos >= c.n_kv/2 && pos < c.n_kv/2 + 3*c.K) {
                scale = 4.0f;
            }
            for (int i = 0; i < c.D; ++i) {
                kf[(size_t) r*c.D + i] = scale*nd(rng);
            }
        }
    }
    if (c.dist == DIST_LARGE) {
        // rows and keys beyond the f16 range take the exact f32 scorer
        for (int s = 0; s < c.ns; ++s) {
            for (int t = 0; t < c.n_tok; t += 3) {
                float * qr = d.q.data() + ((size_t) s*c.n_tok + t)*c.NH*c.D;
                qr[0] = 1.0e5f;
                qr[1] = -7.0e4f;
            }
        }
        if (c.kt == GGML_TYPE_F32) {
            for (int64_t r = 0; r < n_rows; r += 97) {
                kf[(size_t) r*c.D] = 2.0e5f;
            }
        }
        if (c.kt == GGML_TYPE_Q8_0 || c.kt == GGML_TYPE_Q4_0) {
            // an infinite block scale and an infinite query value take the int8 scorers' f32 loop
            for (int64_t r = 0; r < n_rows; r += 4099) {
                kf[(size_t) r*c.D + 40] = 1.0e7f;
            }
            for (int s = 0; s < c.ns; ++s) {
                if (c.n_tok > 5) {
                    d.q[((size_t) s*c.n_tok + 5)*c.NH*c.D + 2] = INFINITY;
                }
            }
        }
    }

    const size_t row_size = ggml_row_size(c.kt, c.D);
    d.k.resize(row_size*(size_t) n_rows);
    const int64_t n = (int64_t) kf.size();
    switch (c.kt) {
        case GGML_TYPE_F32:  memcpy(d.k.data(), kf.data(), (size_t) n*sizeof(float)); break;
        case GGML_TYPE_F16:  ggml_fp32_to_fp16_row(kf.data(), (ggml_fp16_t *) d.k.data(), n); break;
        case GGML_TYPE_BF16: ggml_fp32_to_bf16_row(kf.data(), (ggml_bf16_t *) d.k.data(), n); break;
        default:             ggml_quantize_chunk(c.kt, kf.data(), d.k.data(), 0, n_rows, c.D, nullptr); break;
    }

    if (c.mask == 0) {
        d.m.resize((size_t) c.n_kv*c.n_tok*sizeof(ggml_fp16_t));
        ggml_fp16_t * m = (ggml_fp16_t *) d.m.data();
        const bool zero_bias = c.dist == DIST_TIES || c.dist == DIST_FEW;
        for (int t = 0; t < c.n_tok; ++t) {
            const int64_t hi = causal_hi(c, t);
            for (int64_t j = 0; j < c.n_kv; ++j) {
                const float v = j < hi ? (zero_bias ? 0.0f : -0.5f*ud(rng)) : -INFINITY;
                m[(size_t) t*c.n_kv + j] = ggml_fp32_to_fp16(v);
            }
        }
    } else {
        d.m.resize((size_t) c.mask*c.n_tok*sizeof(int32_t));
        int32_t * m = (int32_t *) d.m.data();
        for (int t = 0; t < c.n_tok; ++t) {
            const int64_t hi = causal_hi(c, t);
            int32_t * e = m + (size_t) t*c.mask;
            if (c.mask == 2) {
                e[0] = 0;
                e[1] = (int32_t) hi;
            } else {
                const int64_t hi0 = (std::min)(hi, (int64_t) 64);
                const int64_t lo1 = (std::max)(hi0, hi - 8192);
                e[0] = 0;
                e[1] = (int32_t) hi0;
                e[2] = (int32_t) lo1;
                e[3] = (int32_t) hi;
            }
        }
    }
}

struct direct_graph {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_cgraph *         gf  = nullptr;
    ggml_tensor * q = nullptr, * k = nullptr, * w = nullptr, * m = nullptr, * L = nullptr, * T = nullptr;

    ~direct_graph() {
        if (buf != nullptr) {
            ggml_backend_buffer_free(buf);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

ggml_tensor * build_indexer(ggml_context * ctx, const test_case & c, ggml_tensor * q, ggml_tensor * k, ggml_tensor * w, ggml_tensor * m) {
    ggml_tensor * L = ggml_lightning_indexer(ctx, q, k, w, m);
    if (c.rot) {
        L->op_params[0] |= 1;
    }
    return L;
}

bool build_direct(ggml_backend_t be, const test_case & c, const host_data & d, direct_graph & g) {
    const ggml_init_params ip = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
    g.ctx = ggml_init(ip);
    if (g.ctx == nullptr) {
        return false;
    }
    g.q = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, c.D, c.NH, c.n_tok, c.ns);
    g.k = ggml_new_tensor_4d(g.ctx, c.kt, c.D, 1, c.n_kv, c.ns);
    g.w = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, c.NH, c.n_tok, 1, c.ns);
    if (c.mask == 0) {
        g.m = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, c.n_kv, c.n_tok, 1, 1);
    } else {
        g.m = ggml_new_tensor_4d(g.ctx, GGML_TYPE_I32, c.mask, c.n_tok, 1, 1);
    }
    g.L = build_indexer(g.ctx, c, g.q, g.k, g.w, g.m);
    g.T = ggml_top_k(g.ctx, g.L, c.K);
    if (c.hint) {
        ggml_top_k_radix_hint(g.T);
    }
    g.gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.gf, g.T);
    g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, be);
    if (g.buf == nullptr) {
        return false;
    }
    ggml_backend_tensor_set(g.q, d.q.data(), 0, ggml_nbytes(g.q));
    ggml_backend_tensor_set(g.k, d.k.data(), 0, ggml_nbytes(g.k));
    ggml_backend_tensor_set(g.w, d.w.data(), 0, ggml_nbytes(g.w));
    ggml_backend_tensor_set(g.m, d.m.data(), 0, ggml_nbytes(g.m));
    return true;
}

struct run_result {
    std::vector<int32_t> idx;
    std::vector<float>   scores;
    uint64_t             stats[4] = {0, 0, 0, 0};
};

bool run_direct(ggml_backend_t be, const int dev, const spt_api & api, direct_graph & g, const int mode, const int bias, const int dump,
        const bool read_scores, run_result & r) {
    api.set_test(mode, bias, dump);
    api.get_stats(dev, r.stats, 1);
    ggml_backend_tensor_memset(g.L, 0xff, 0, ggml_nbytes(g.L));
    ggml_backend_tensor_memset(g.T, 0xff, 0, ggml_nbytes(g.T));
    if (ggml_backend_graph_compute(be, g.gf) != GGML_STATUS_SUCCESS) {
        return false;
    }
    r.idx.resize(ggml_nelements(g.T));
    ggml_backend_tensor_get(g.T, r.idx.data(), 0, ggml_nbytes(g.T));
    if (read_scores) {
        r.scores.resize(ggml_nelements(g.L));
        ggml_backend_tensor_get(g.L, r.scores.data(), 0, ggml_nbytes(g.L));
    }
    api.get_stats(dev, r.stats, 1);
    return true;
}

// exact top-k by (ordered key desc, column asc), returned in ascending column order
void host_topk(const float * s, const int64_t n, const int K, std::vector<uint64_t> & tmp, std::vector<int32_t> & out) {
    tmp.resize((size_t) n);
    for (int64_t j = 0; j < n; ++j) {
        tmp[(size_t) j] = ((uint64_t) topk_hist_ord_key(s[j]) << 32) | (uint64_t) (0xffffffffu - (uint32_t) j);
    }
    std::nth_element(tmp.begin(), tmp.begin() + K, tmp.end(), std::greater<uint64_t>());
    out.resize(K);
    for (int i = 0; i < K; ++i) {
        out[i] = (int32_t) (0xffffffffu - (uint32_t) (tmp[i] & 0xffffffffu));
    }
    std::sort(out.begin(), out.end());
}

struct agree_result {
    int64_t total       = 0;
    int64_t mismatched  = 0;
    int64_t unexplained = 0;
    int64_t mask_diff   = 0;
    double  max_score_diff = 0.0;
    bool    base_scores = true;
};

// fused vs unfused indices per row as sets; a swap is explained when the fused scores of the swapped columns lie within
// twice the row's largest fused-vs-unfused score difference of the fused k-th score
agree_result compare_to_base(const test_case & c, const run_result & f, const run_result & b, const bool check_scores) {
    agree_result a;
    const int64_t n_rows = (int64_t) c.n_tok*c.ns;
    std::vector<int32_t> fa, ba, only;
    for (int64_t r = 0; r < n_rows; ++r) {
        fa.assign(f.idx.begin() + r*c.K, f.idx.begin() + (r + 1)*c.K);
        ba.assign(b.idx.begin() + r*c.K, b.idx.begin() + (r + 1)*c.K);
        std::sort(fa.begin(), fa.end());
        std::sort(ba.begin(), ba.end());
        only.clear();
        std::set_symmetric_difference(fa.begin(), fa.end(), ba.begin(), ba.end(), std::back_inserter(only));
        a.total      += c.K;
        a.mismatched += (int64_t) only.size()/2;
        if (only.empty() || !check_scores) {
            continue;
        }
        const float * fs = f.scores.data() + r*c.n_kv;
        const float * bs = b.scores.data() + r*c.n_kv;
        double   diff = 0.0;
        uint32_t kth  = 0xffffffffu;
        for (int i = 0; i < c.K; ++i) {
            const int32_t col = fa[i];
            if (col >= 0 && col < c.n_kv) {
                kth = (std::min)(kth, topk_hist_ord_key(fs[col]));
            }
        }
        for (int64_t j = 0; j < c.n_kv; ++j) {
            if (std::isnan(bs[j])) {
                a.base_scores = false;
                break;
            }
            if (std::isinf(fs[j]) != std::isinf(bs[j])) {
                a.mask_diff++;
            } else if (!std::isinf(fs[j])) {
                diff = (std::max)(diff, (double) std::fabs(fs[j] - bs[j]));
            }
        }
        if (!a.base_scores) {
            continue;
        }
        a.max_score_diff = (std::max)(a.max_score_diff, diff);
        float kth_score = 0.0f;
        for (int i = 0; i < c.K; ++i) {
            if (fa[i] >= 0 && fa[i] < c.n_kv && topk_hist_ord_key(fs[fa[i]]) == kth) {
                kth_score = fs[fa[i]];
                break;
            }
        }
        for (const int32_t col : only) {
            if (col < 0 || col >= c.n_kv) {
                a.unexplained++;
                continue;
            }
            const float sf = fs[col];
            const bool  ok = (std::isinf(sf) && std::isinf(kth_score)) ||
                             std::fabs((double) sf - (double) kth_score) <= 2.0*diff + 1e-6*std::fabs((double) kth_score);
            if (!ok) {
                a.unexplained++;
            }
        }
    }
    return a;
}

struct sched_result {
    size_t               buf_size     = 0;
    size_t               cpu_buf_size = 0;
    bool                 elided       = false;
    std::vector<int32_t> idx;
};

enum sched_stage { SCHED_RESERVE, SCHED_ALLOC, SCHED_COMPUTE };

// builds the indexer -> top-k graph on the given inputs through the scheduler (graph_optimize plans the elision)
bool run_sched(ggml_backend_t be, ggml_backend_t cpu, const spt_api & api, const test_case & c, const direct_graph & in, const int mode,
        const sched_stage stage, sched_result & r) {
    api.set_test(mode, 0, 0);
    ggml_backend_t backends[2] = { be, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 64, false, false);
    const ggml_init_params ip = { ggml_tensor_overhead()*8 + ggml_graph_overhead_custom(64, false), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * L = build_indexer(ctx, c, in.q, in.k, in.w, in.m);
    ggml_tensor * T = ggml_top_k(ctx, L, c.K);
    if (c.hint) {
        ggml_top_k_radix_hint(T);
    }
    ggml_set_output(T);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(gf, T);

    bool ok = ggml_backend_sched_reserve(sched, gf);
    if (ok) {
        r.buf_size     = ggml_backend_sched_get_buffer_size(sched, be);
        r.cpu_buf_size = ggml_backend_sched_get_buffer_size(sched, cpu);
    }
    if (ok && stage != SCHED_RESERVE) {
        ok = ggml_backend_sched_alloc_graph(sched, gf);
        r.elided = ok && L->data == nullptr && L->buffer == nullptr;
    }
    if (ok && stage == SCHED_COMPUTE) {
        ok = ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
        if (ok) {
            r.idx.resize(ggml_nelements(T));
            ggml_backend_tensor_get(T, r.idx.data(), 0, ggml_nbytes(T));
        }
    }
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    return ok;
}

struct checker {
    bool        ok = true;
    std::string why;

    void expect(const bool cond, const char * what) {
        if (!cond) {
            ok = false;
            why += why.empty() ? what : std::string("; ") + what;
        }
    }
};

// the unfused path scores these with the 4-head int8 tensor-core prefill scorer, whose arithmetic the fused one copies
bool int8_bitwise(const test_case & c) {
    return c.D == 128 && c.NH == 4 && (c.kt == GGML_TYPE_Q8_0 || c.kt == GGML_TYPE_Q4_0) && (c.mask == 0 || c.mask == 2) &&
           c.n_tok >= 8;
}

bool test_parity_case(ggml_backend_t be, ggml_backend_t cpu, const int dev, const spt_api & api, const test_case & c, const uint64_t seed) {
    host_data d;
    gen_data(c, seed, d);
    direct_graph g;
    if (!build_direct(be, c, d, g)) {
        printf("  FAIL %s: could not build the graph\n", case_name(c).c_str());
        return false;
    }
    const int64_t n_rows  = (int64_t) c.n_tok*c.ns;
    const bool    tok_ok  = c.n_tok >= api.min_tok(c.NH);
    const bool    rot_ok  = !c.rot || (c.D == 128 && (c.NH == 4 || c.NH == 16));
    const bool    kv_ok   = c.n_kv >= api.min_kv(c.NH, c.n_tok, c.K, c.D, c.kt) && c.K < c.n_kv;
    const bool    fusable = tok_ok && rot_ok && kv_ok;
    checker       ck;

    run_result base, fused, under, over, checked;
    ck.expect(run_direct(be, dev, api, g, 0, 0, 0, true, base), "unfused compute failed");
    ck.expect(base.stats[3] == 0, "=0 still ran the fused pipeline");
    ck.expect(run_direct(be, dev, api, g, 1, 0, 1, true, fused), "fused compute failed");
    if (!ck.ok) {
        printf("  FAIL %s: %s\n", case_name(c).c_str(), ck.why.c_str());
        return false;
    }

    if (!fusable) {
        sched_result s1;
        ck.expect(fused.stats[3] == 0, "fused a shape it must decline");
        ck.expect(fused.idx == base.idx, "unfused results changed with =1");
        ck.expect(run_sched(be, cpu, api, c, g, 1, SCHED_ALLOC, s1), "sched =1 alloc failed");
        ck.expect(!s1.elided, "sched =1 elided the score matrix of a declined shape");
        const char * why = !tok_ok ? "n_tokens below the floor" : (!rot_ok ? "rotated pool outside D128 NH4/16" : "n_kv below the floor");
        printf("  %s %s: not fused (%s, min_tok %d)%s%s\n", ck.ok ? "PASS" : "FAIL", case_name(c).c_str(), why, api.min_tok(c.NH),
                ck.ok ? "" : ": ", ck.why.c_str());
        return ck.ok;
    }

    ck.expect(fused.stats[3] > 0, "fused pipeline did not run");

    // 1. exact against the fused scorer's own scores
    int64_t bad_rows = 0, unwritten = 0, order_bad = 0;
    std::vector<uint64_t> tmp;
    std::vector<int32_t>  ref;
    for (int64_t r = 0; r < n_rows; ++r) {
        const float * s = fused.scores.data() + r*c.n_kv;
        for (int64_t j = 0; j < c.n_kv; ++j) {
            unwritten += std::isnan(s[j]) ? 1 : 0;
        }
        const int32_t * o = fused.idx.data() + r*c.K;
        for (int i = 0; i < c.K; ++i) {
            if (o[i] < 0 || o[i] >= c.n_kv || (i > 0 && o[i] <= o[i - 1])) {
                order_bad++;
                break;
            }
        }
        host_topk(s, c.n_kv, c.K, tmp, ref);
        if (memcmp(ref.data(), o, (size_t) c.K*sizeof(int32_t)) != 0) {
            bad_rows++;
        }
    }
    ck.expect(unwritten == 0, "dumped scores not fully written");
    ck.expect(order_bad == 0, "indices out of range or not strictly ascending");
    ck.expect(bad_rows == 0, "fused top-k differs from the exact top-k of its own scores");

    // 2. every row through the exact fallback
    ck.expect(run_direct(be, dev, api, g, 1, 1, 0, false, under), "underflow run failed");
    ck.expect(run_direct(be, dev, api, g, 1, 2, 0, false, over), "overflow run failed");
    ck.expect(under.idx == fused.idx, "forced-underflow fallback differs");
    ck.expect(over.idx == fused.idx, "forced-overflow fallback differs");
    ck.expect(under.stats[2] == (uint64_t) n_rows, "forced underflow did not send every row to the fallback");
    ck.expect(over.stats[2] == (uint64_t) n_rows, "forced overflow did not send every row to the fallback");

    // 3. =2 runtime check
    ck.expect(run_direct(be, dev, api, g, 2, 0, 0, false, checked), "=2 run failed");
    ck.expect(checked.idx == fused.idx, "=2 differs");

    // 4. agreement with the unfused path, bit-exact scores where both use the int8 tensor-core scorer
    const bool         bitwise    = int8_bitwise(c);
    const bool         check_base = c.dist != DIST_LARGE;
    const agree_result a          = compare_to_base(c, fused, base, check_base);
    if (check_base && a.base_scores) {
        ck.expect(a.unexplained == 0, "unexplained differences vs the unfused path");
        ck.expect(a.mask_diff == 0, "masked keys differ from the unfused path");
    }
    int64_t bit_diff = 0;
    if (bitwise) {
        for (size_t i = 0; i < fused.scores.size(); ++i) {
            bit_diff += topk_hist_ord_key(fused.scores[i]) != topk_hist_ord_key(base.scores[i]) ? 1 : 0;
        }
        ck.expect(bit_diff == 0, "int8 scores differ from the unfused int8 scorer");
        ck.expect(a.mismatched == 0, "indices differ from the unfused int8 path");
    }

    // 4b. the same case without the top-k hint: same fused indices; agreement with the unhinted =0 top-k
    agree_result au;
    {
        test_case cu = c;
        cu.hint = false;
        direct_graph gu;
        run_result   base_u, fused_u;
        ck.expect(build_direct(be, cu, d, gu), "unhinted graph build failed");
        ck.expect(run_direct(be, dev, api, gu, 0, 0, 0, false, base_u), "unhinted unfused compute failed");
        ck.expect(run_direct(be, dev, api, gu, 1, 0, 0, false, fused_u), "unhinted fused compute failed");
        ck.expect(fused_u.idx == fused.idx, "fused indices depend on the top-k hint");
        // the indexer does not depend on the hint: reuse the scores of the hinted runs
        if (check_base) {
            base_u.scores  = base.scores;
            fused_u.scores = fused.scores;
        }
        au = compare_to_base(c, fused_u, base_u, check_base);
        if (check_base && au.base_scores) {
            ck.expect(au.unexplained == 0, "unexplained differences vs the unhinted unfused path");
        }
    }

    // 5. scheduler: no score matrix memory when fused, and the elided path gives the same indices
    sched_result s0, s1;
    ck.expect(run_sched(be, cpu, api, c, g, 0, SCHED_RESERVE, s0), "sched =0 reserve failed");
    ck.expect(run_sched(be, cpu, api, c, g, 1, SCHED_COMPUTE, s1), "sched =1 run failed");
    ck.expect(s0.buf_size >= ggml_nbytes(g.L), "sched =0 buffer smaller than the score matrix");
    ck.expect(s1.elided, "sched =1 allocated the score matrix");
    ck.expect(s1.buf_size <= ggml_nbytes(g.T) + 65536, "sched =1 buffer larger than the top-k output");
    ck.expect(s1.idx == fused.idx, "elided path differs");

    // 6. CUDA graph capture of one fused run
    api.set_test(1, 0, 0);
    ggml_backend_tensor_memset(g.T, 0xff, 0, ggml_nbytes(g.T));
    const int cap = api.capture_test(be, g.T, 3);
    std::vector<int32_t> cap_idx(ggml_nelements(g.T));
    ggml_backend_tensor_get(g.T, cap_idx.data(), 0, ggml_nbytes(g.T));
    ck.expect(cap == 0, "CUDA graph capture/replay failed");
    ck.expect(cap_idx == fused.idx, "captured replay differs");

    const double surv = fused.stats[0] > 0 ? (double) fused.stats[1]/(double) fused.stats[0] : 0.0;
    char bits[64] = "";
    if (bitwise) {
        snprintf(bits, sizeof(bits), ", int8 score bit diffs %lld", (long long) bit_diff);
    }
    printf("  %s %s: exact %lld/%lld rows, fallback rows %llu/%lld, kept/row %.0f (%.2fx K), vs =0 agree %.4f%% "
            "(%lld swaps, %lld unexplained%s, max score diff %.3g%s), unhinted =0 %lld swaps, buf %.2f -> %.2f MiB, capture rc %d%s%s\n",
            ck.ok ? "PASS" : "FAIL", case_name(c).c_str(), (long long) (n_rows - bad_rows), (long long) n_rows,
            (unsigned long long) fused.stats[2], (long long) n_rows, surv, surv/c.K,
            a.total > 0 ? 100.0*(double) (a.total - a.mismatched)/(double) a.total : 100.0, (long long) a.mismatched,
            (long long) a.unexplained, check_base ? (a.base_scores ? "" : ", unfused scores unavailable") : ", not checked",
            a.max_score_diff, bits, (long long) au.mismatched, s0.buf_size/1048576.0, s1.buf_size/1048576.0, cap,
            ck.ok ? "" : "\n    -> ", ck.why.c_str());
    return ck.ok;
}

std::vector<test_case> parity_cases(const bool quick) {
    const ggml_type F16 = GGML_TYPE_F16, BF16 = GGML_TYPE_BF16, F32 = GGML_TYPE_F32, Q8 = GGML_TYPE_Q8_0, Q4 = GGML_TYPE_Q4_0;
    std::vector<test_case> v = {
        //  D   NH  tok ns  n_kv     K     kt    mask rot    dist
        { 128, 64,  64, 1,  16384, 2048,  F16,  0, false, DIST_GAUSS },
        { 128, 32,  32, 1,  65536, 1024,  BF16, 2, false, DIST_GAUSS },
        { 128, 16,  16, 1,  65536, 2048,  Q8,   2, true,  DIST_GAUSS },
        { 128,  4,  16, 1,  16384,  512,  Q4,   0, false, DIST_GAUSS },
        { 256, 16,  16, 1,  32768, 2048,  F16,  4, false, DIST_GAUSS },
        { 256,  4,  16, 2,  16384,  256,  F32,  0, false, DIST_LARGE },
        { 128, 64,  64, 1, 131072, 2048,  F16,  0, false, DIST_SPIKE },
        { 128, 32,  16, 2,  65536, 2048,  F16,  0, false, DIST_TIES },
        { 128, 16,   8, 1,  16384, 2048,  F32,  0, false, DIST_FEW },
        { 128, 64,   4, 1,  32768, 2048,  Q8,   2, false, DIST_FEW },
        { 128,  4, 256, 1,  16384,   64,  BF16, 4, false, DIST_GAUSS },
        { 128,  4,  16, 1,  32768, 2048,  Q4,   0, true,  DIST_GAUSS },
        { 128, 16,   8, 1,  16384,    1,  F16,  2, false, DIST_GAUSS },
        { 128, 16,   8, 2,  16384, 2048,  F16,  2, true,  DIST_RAMP },
        { 128,  4,  64, 1,  65536, 2048,  Q8,   2, true,  DIST_SPIKE },
        { 128, 32,   4, 1,  65536, 2048,  F16,  2, false, DIST_GAUSS },
        // int8 tensor-core scorer: bit-exact against the unfused 4-head scorer, then the other head counts and masks
        { 128,  4, 512, 1,  32768, 2048,  Q8,   2, false, DIST_GAUSS },
        { 128,  4,  64, 1,  65536, 2048,  Q8,   0, false, DIST_RAMP },
        { 128,  4,  48, 1,  16384, 2048,  Q8,   2, true,  DIST_TIES },
        { 128,  4,  32, 1,  32768, 1024,  Q8,   2, false, DIST_FEW },
        { 128,  4,  40, 1,  32768, 2048,  Q8,   2, false, DIST_LARGE },
        { 128,  4,  24, 2,  16384,  512,  Q4,   2, true,  DIST_LARGE },
        { 128,  4,  64, 1,  32768, 2048,  Q8,   4, false, DIST_GAUSS },
        { 128,  4,  16, 1,  16384, 2048,  Q4,   2, false, DIST_SPIKE },
        { 128, 16,  32, 1,  32768, 2048,  Q4,   4, true,  DIST_GAUSS },
        { 128, 16,  64, 1,  65536, 2048,  Q8,   0, false, DIST_TIES },
        { 128, 32,  16, 1,  32768, 2048,  Q8,   2, false, DIST_LARGE },
        { 128, 32,   8, 2,  16384,  256,  Q4,   0, false, DIST_RAMP },
        { 128, 64,  16, 1,  65536, 2048,  Q8,   4, false, DIST_SPIKE },
        { 128, 64,   4, 1,  16384, 2048,  Q4,   2, false, DIST_GAUSS },
        // declined: n_kv below the floor (16384), rotated pool with 32/64 heads, decode and one token below the floor
        { 128, 16,   8, 1,   3000,  512,  F16,  0, false, DIST_GAUSS },
        { 128,  4,  64, 1,  12288,  512,  Q8,   2, false, DIST_GAUSS },
        { 128, 64,  16, 1,  16000, 1024,  F16,  2, false, DIST_GAUSS },
        { 128, 32,   4, 1,  32768, 2048,  Q4,   0, true,  DIST_GAUSS },
        { 128, 64,   4, 2,  16384, 2048,  F16,  2, true,  DIST_RAMP },
        { 128, 64,   1, 1,  65536, 2048,  F16,  2, false, DIST_GAUSS },
        { 128, 16,   1, 1,  65536, 2048,  Q8,   2, true,  DIST_GAUSS },
        { 128,  4,   1, 1,  16384,  512,  Q4,   0, false, DIST_GAUSS },
        { 256, 16,   1, 1,  32768, 2048,  F16,  4, false, DIST_GAUSS },
        { 128,  4,  15, 1,  16384, 2048,  Q8,   2, false, DIST_GAUSS },
        { 128, 16,   7, 1,  16384, 2048,  F16,  2, false, DIST_GAUSS },
        { 128, 32,   3, 1,  16384, 2048,  F16,  2, false, DIST_GAUSS },
    };
    if (!quick) {
        v.push_back({ 128, 64,   4, 1, 262144, 2048, Q8,  2, false, DIST_GAUSS });
        v.push_back({ 128, 64,   8, 1, 262144, 2048, F16, 0, false, DIST_RAMP });
        v.push_back({ 256, 16,   8, 1, 262144, 2048, F16, 4, false, DIST_SPIKE });
        v.push_back({ 128,  4,  64, 1, 262144, 2048, Q8,  2, true,  DIST_GAUSS });
    }
    return v;
}

double time_ms(ggml_backend_t be, ggml_cgraph * gf, const int iters) {
    for (int i = 0; i < 3; ++i) {
        ggml_backend_graph_compute(be, gf);
    }
    std::vector<double> t(iters);
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(be, gf);
        t[i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    std::sort(t.begin(), t.end());
    return t[iters/2];
}

// compute buffer of the indexer -> top-k graph with =0 and =1, from ggml_backend_sched_reserve only (inputs are allocated,
// never filled, nothing is computed)
bool bench_reserve(ggml_backend_t be, ggml_backend_t cpu, const spt_api & api, const test_case & c) {
    direct_graph g;
    const ggml_init_params ip = { ggml_tensor_overhead()*8, nullptr, true };
    g.ctx = ggml_init(ip);
    g.q = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, c.D, c.NH, c.n_tok, c.ns);
    g.k = ggml_new_tensor_4d(g.ctx, c.kt, c.D, 1, c.n_kv, c.ns);
    g.w = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, c.NH, c.n_tok, 1, c.ns);
    g.m = ggml_new_tensor_4d(g.ctx, GGML_TYPE_I32, c.mask, c.n_tok, 1, 1);
    g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, be);
    sched_result s0, s1;
    if (g.buf == nullptr || !run_sched(be, cpu, api, c, g, 0, SCHED_RESERVE, s0) || !run_sched(be, cpu, api, c, g, 1, SCHED_RESERVE, s1)) {
        printf("%s: reserve failed\n", case_name(c).c_str());
        return false;
    }
    const double mib = 1048576.0;
    printf("reserve-only D%d NH%d %s n_kv %lld tok %d K %d: CUDA buf =0 %.2f MiB, =1 %.2f MiB (CPU buf %.2f / %.2f MiB), "
            "score matrix %.2f MiB, top-k output %.2f MiB\n", c.D, c.NH, ggml_type_name(c.kt), (long long) c.n_kv, c.n_tok, c.K,
            s0.buf_size/mib, s1.buf_size/mib, s0.cpu_buf_size/mib, s1.cpu_buf_size/mib,
            (double) c.n_kv*c.n_tok*c.ns*sizeof(float)/mib, (double) c.K*c.n_tok*c.ns*sizeof(int32_t)/mib);
    fflush(stdout);
    return true;
}

struct bench_row {
    int       D, NH;
    ggml_type kt;
    int64_t   n_kv;
    int       n_tok;
    bool      fused;
    double    t0, t1;
};

bool bench_one(ggml_backend_t be, ggml_backend_t cpu, const int dev, const spt_api & api, const int iters, const test_case & c,
        std::vector<bench_row> & rows) {
    host_data d;
    gen_data(c, 99, d);
    direct_graph g;
    if (!build_direct(be, c, d, g)) {
        printf("%s: could not build the graph\n", case_name(c).c_str());
        return false;
    }
    run_result base, fused;
    if (!run_direct(be, dev, api, g, 0, 0, 0, false, base) || !run_direct(be, dev, api, g, 1, 0, 0, false, fused)) {
        printf("%s: compute failed\n", case_name(c).c_str());
        return false;
    }
    const agree_result a = compare_to_base(c, fused, base, false);

    api.set_test(0, 0, 0);
    const double t0 = time_ms(be, g.gf, iters);
    api.set_test(1, 0, 0);
    const double t1 = time_ms(be, g.gf, iters);

    sched_result s0, s1;
    run_sched(be, cpu, api, c, g, 0, SCHED_RESERVE, s0);
    run_sched(be, cpu, api, c, g, 1, SCHED_RESERVE, s1);

    char name[128];
    snprintf(name, sizeof(name), "D%d NH%d %s n_kv %lld tok %d", c.D, c.NH, ggml_type_name(c.kt), (long long) c.n_kv, c.n_tok);
    const double surv = fused.stats[0] > 0 ? (double) fused.stats[1]/(double) fused.stats[0]/c.K : 0.0;
    printf("%-44s %5s %10.3f %10.3f %6.3fx %12.2f %12.2f %9.2f %5llu/%-5d %9.4f\n", name, fused.stats[3] > 0 ? "yes" : "no",
            t0, t1, t1 > 0.0 ? t0/t1 : 0.0, s0.buf_size/1048576.0, s1.buf_size/1048576.0, surv,
            (unsigned long long) fused.stats[2], c.n_tok*c.ns,
            a.total > 0 ? 100.0*(double) (a.total - a.mismatched)/(double) a.total : 100.0);
    fflush(stdout);
    rows.push_back({ c.D, c.NH, c.kt, c.n_kv, c.n_tok, fused.stats[3] > 0, t0, t1 });
    return true;
}

void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// the n_kv floor without GGML_CUDA_SPARSE_PRETHRESH_MIN_KV (read on every call)
int default_min_kv(const spt_api & api, const int NH, const int n_tok, const int K, const int D, const ggml_type kt) {
    const char *      e    = getenv("GGML_CUDA_SPARSE_PRETHRESH_MIN_KV");
    const std::string prev = e != nullptr ? e : "";
    set_env("GGML_CUDA_SPARSE_PRETHRESH_MIN_KV", "");
    const int v = api.min_kv(NH, n_tok, K, D, (int) kt);
    set_env("GGML_CUDA_SPARSE_PRETHRESH_MIN_KV", prev.c_str());
    return v;
}

// the default floor follows the RTX 3090 crossovers of the bench sweep
bool test_floor(const spt_api & api) {
    struct row { int NH, n_tok, K, D; ggml_type kt; int want; };
    const std::vector<row> rows = {
        {  4,   16, 2048, 128, GGML_TYPE_Q8_0,  32768 }, {  4,  64, 2048, 128, GGML_TYPE_Q4_0,  32768 },
        {  4,  256, 2048, 128, GGML_TYPE_Q8_0,  65536 }, {  4, 512, 2048, 128, GGML_TYPE_Q8_0, 131072 },
        {  4,   64, 2048, 128, GGML_TYPE_F16,   65536 }, {  4,  65, 2048, 128, GGML_TYPE_F16,  INT_MAX },
        {  4,   64, 2048, 256, GGML_TYPE_Q8_0,  65536 }, { 16, 512, 2048, 128, GGML_TYPE_Q8_0,  16384 },
        { 32,   64, 2048, 128, GGML_TYPE_F16,   16384 }, { 64,  64, 2048, 128, GGML_TYPE_F16,   32768 },
        { 64,  128, 2048, 128, GGML_TYPE_F16,   16384 }, { 32,  64, 4096, 128, GGML_TYPE_F16,   32768 },
    };
    bool ok = true;
    for (const row & r : rows) {
        const int got = default_min_kv(api, r.NH, r.n_tok, r.K, r.D, r.kt);
        if (got != r.want) {
            printf("  FAIL floor NH%d tok %d K %d D%d %s: %d, want %d\n", r.NH, r.n_tok, r.K, r.D, ggml_type_name(r.kt), got, r.want);
            ok = false;
        }
    }
    printf("floor: %s\n", ok ? "OK" : "FAILED");
    return ok;
}

// causal prefill sweep: the batch is the last n_tok tokens of an n_kv context, K 2048, [lo, hi) mask, hinted top-k
bool bench(ggml_backend_t be, ggml_backend_t cpu, const int dev, const spt_api & api, const int iters) {
    struct shape { int NH; ggml_type kt; };
    const std::vector<shape>   sweep = { { 4, GGML_TYPE_Q8_0 }, { 4, GGML_TYPE_F16 }, { 32, GGML_TYPE_F16 }, { 64, GGML_TYPE_F16 } };
    const std::vector<int64_t> kvs   = { 16384, 32768, 65536, 131072, 262144 };
    const std::vector<int>     toks  = { 64, 256, 512 };

    printf("MIN_KV=%s, top-k env: SELECT=%s HIST_DIRECT=%s TIE_KEY=%s\n", getenv("GGML_CUDA_SPARSE_PRETHRESH_MIN_KV"), getenv("GGML_CUDA_TOPK_SELECT"),
            getenv("GGML_CUDA_TOPK_HIST_DIRECT"), getenv("GGML_CUDA_TOPK_TIE_KEY"));
    printf("%-44s %5s %10s %10s %7s %12s %12s %9s %11s %9s\n", "shape (K 2048, I32 mask, hinted)", "fused", "=0 ms", "=1 ms",
            "speedup", "=0 buf MiB", "=1 buf MiB", "kept/K", "fb rows", "agree %");
    std::vector<bench_row> rows;
    bool ok = true;
    for (const shape & sh : sweep) {
        for (const int n_tok : toks) {
            for (const int64_t n_kv : kvs) {
                ok = bench_one(be, cpu, dev, api, iters, { 128, sh.NH, n_tok, 1, n_kv, 2048, sh.kt, 2, false, DIST_GAUSS }, rows) && ok;
            }
        }
    }
    for (const int64_t n_kv : { (int64_t) 32768, (int64_t) 131072 }) {
        ok = bench_one(be, cpu, dev, api, iters, { 128, 16, 256, 1, n_kv, 2048, GGML_TYPE_Q8_0, 2, false, DIST_GAUSS }, rows) && ok;
        ok = bench_one(be, cpu, dev, api, iters, { 128,  4, 512, 1, n_kv, 2048, GGML_TYPE_Q4_0, 2, false, DIST_GAUSS }, rows) && ok;
        ok = bench_one(be, cpu, dev, api, iters, { 128,  4, 512, 1, n_kv, 2048, GGML_TYPE_Q8_0, 2, true,  DIST_GAUSS }, rows) && ok;
    }

    // per shape and batch: the smallest swept n_kv from which every larger swept n_kv is fused and at least as fast
    printf("crossover (fused >= unfused from this n_kv up) vs the default floor:\n");
    for (const shape & sh : sweep) {
        for (const int n_tok : toks) {
            int64_t from = -1;
            for (auto it = kvs.rbegin(); it != kvs.rend(); ++it) {
                const bench_row * r = nullptr;
                for (const bench_row & x : rows) {
                    if (x.NH == sh.NH && x.kt == sh.kt && x.n_kv == *it && x.n_tok == n_tok) {
                        r = &x;
                    }
                }
                if (r == nullptr || !r->fused || r->t1 > r->t0) {
                    break;
                }
                from = *it;
            }
            const int floor = default_min_kv(api, sh.NH, n_tok, 2048, 128, sh.kt);
            printf("  D128 NH%-2d %-4s tok %3d: %s%-8lld default floor %s%d\n", sh.NH, ggml_type_name(sh.kt), n_tok,
                    from < 0 ? "never (in the sweep) " : "", (long long) (from < 0 ? 0 : from), floor == INT_MAX ? "never " : "",
                    floor == INT_MAX ? 0 : floor);
        }
    }
    fflush(stdout);

    ok = bench_reserve(be, cpu, api, { 128, 64, 2048, 1, 262144, 2048, GGML_TYPE_F16,  2, false, DIST_GAUSS }) && ok;
    ok = bench_reserve(be, cpu, api, { 128,  4, 2048, 1, 262144, 2048, GGML_TYPE_Q8_0, 2, false, DIST_GAUSS }) && ok;
    return ok;
}

} // namespace

int main(int argc, char ** argv) {
    std::string mode   = "parity";
    int         device = 0;
    int         iters  = 20;
    bool        quick  = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (a == "--device" && i + 1 < argc) {
            device = atoi(argv[++i]);
        } else if (a == "--iters" && i + 1 < argc) {
            iters = (std::max)(1, atoi(argv[++i]));
        } else if (a == "--quick") {
            quick = true;
        } else {
            fprintf(stderr, "usage: %s [--mode parity|bench|all] [--device N] [--iters N] [--quick]\n", argv[0]);
            return 1;
        }
    }

    // mode switches between runs of one graph must not replay a CUDA graph captured under the previous mode
    set_env("GGML_CUDA_DISABLE_GRAPHS", "1");
    // the unfused top-k as the model presets run it (read once, at the first top-k)
    for (const char * e : { "GGML_CUDA_TOPK_SELECT", "GGML_CUDA_TOPK_HIST_DIRECT", "GGML_CUDA_TOPK_TIE_KEY" }) {
        if (getenv(e) == nullptr) {
            set_env(e, "1");
        }
    }

    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (reg == nullptr || ggml_backend_cuda_get_device_count() <= device) {
        printf("SKIP: no CUDA device %d\n", device);
        return 77;
    }
    spt_api api;
    api.set_test     = (spt_set_test_t)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_sparse_prethresh_set_test");
    api.get_stats    = (spt_get_stats_t)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_sparse_prethresh_get_stats");
    api.capture_test = (spt_capture_test_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_sparse_prethresh_capture_test");
    api.device_ok    = (spt_device_ok_t)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_sparse_prethresh_device_ok");
    api.min_tok      = (spt_min_tok_t)      ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_sparse_prethresh_min_tok");
    api.min_kv       = (spt_min_kv_t)       ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_sparse_prethresh_min_kv");
    if (api.set_test == nullptr || api.get_stats == nullptr || api.capture_test == nullptr || api.device_ok == nullptr ||
        api.min_tok == nullptr || api.min_kv == nullptr) {
        printf("SKIP: CUDA backend without the sparse pre-threshold test hooks\n");
        return 77;
    }
    if (!api.device_ok(device)) {
        printf("SKIP: device %d is not sm_80..sm_89 (or the build has no sm_80+ code)\n", device);
        return 77;
    }

    ggml_backend_t be  = ggml_backend_cuda_init(device);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (be == nullptr || cpu == nullptr) {
        printf("SKIP: could not init the CUDA or CPU backend\n");
        return 77;
    }

    bool ok = test_floor(api);
    // parity and the sweep run the fused kernels below the default floor; the 8 k minimum still applies
    const char * min_kv_env = getenv("GGML_CUDA_SPARSE_PRETHRESH_MIN_KV");
    if (min_kv_env == nullptr || min_kv_env[0] == '\0') {
        set_env("GGML_CUDA_SPARSE_PRETHRESH_MIN_KV", "16384");
    }
    if (mode == "parity" || mode == "all") {
        const std::vector<test_case> cases = parity_cases(quick);
        int n_pass = 0;
        printf("parity: %zu cases\n", cases.size());
        for (size_t i = 0; i < cases.size(); ++i) {
            const bool p = test_parity_case(be, cpu, device, api, cases[i], 1234 + i);
            n_pass += p ? 1 : 0;
            fflush(stdout);
        }
        printf("parity: %d/%zu passed\n", n_pass, cases.size());
        ok = ok && n_pass == (int) cases.size();
    }
    if (mode == "bench" || mode == "all") {
        ok = bench(be, cpu, device, api, iters) && ok;
    }
    api.set_test(-1, -1, 0);

    ggml_backend_free(cpu);
    ggml_backend_free(be);
    printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
