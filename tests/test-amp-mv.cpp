// The Ampere paths of plain weights must not be less accurate than the generic kernels: one-row mat-vecs (ggml-cuda/amp-mv.cuh), 2 to 8 rows
// (amp-mt.cuh, amp-mq8.cuh), prompt mat-muls (amp-mm.cuh), decode and prompt attention (amp-attn.cuh, amp-fa.cuh).
//
// Every case runs a small graph on the GPU backend twice, in forked children (the switches are read once per process): with
// GGML_CUDA_AMP_MV, _MT, _MQ8, _MM, _ME, _Q8S, _ATTN, _FA and GGML_CUDA_ROUTERT_V2 = 0 and with the defaults. The reference is the same graph on the CPU backend with the weights dequantized to F32, so
// it has no activation quantization. Reported per output: NMSE of the old path, of the new path and of the CPU backend with the
// quantized weights. One product (mv, glu) fails if the new NMSE is more than 1% above the old one: both quantize the same activation.
// The outputs of a layer sit behind several quantizations whose roundings differ, so one case scatters by +-25%: they fail together,
// if the geometric mean of new/old is above 1.03, or alone above 1.5.
//   mv    y = W x + b                        glu   y = GLU(Wg x, Wu x)      x: `cols` rows
//   layer o = Wo a + r, norm, GLU FFN + o, norm, Q / K / V with bias, rotation, F16 cache writes: every launch of the path
//   attn  `cols` query tokens against F16 K / V: head size K, rows cells, masks with holes; fails above 1.25 x the generic kernel.
//         With a gate type: also o = Wo y, whose activation the attention launch writes
//   moe   norm, F32 router with softmax and top 8 of hkv experts, GLU experts, weighted sum + residual; `gate` is the type of the down
//         projection. Judged like layer: the activation is quantized twice
// Needs a CUDA device, skips without one.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
int main() {
    printf("test-amp-mv: needs fork, skipped\n");
    return 0;
}
#else
#include <sys/wait.h>
#include <unistd.h>

struct test_def {
    std::string kind;
    ggml_type   type;
    int64_t     K;
    int64_t     rows;
    int         rope; // GGML_ROPE_TYPE_NORMAL / NEOX
    bool        bias;
    ggml_type   gate = GGML_TYPE_COUNT; // weight type of the GLU gate, COUNT = type
    int         hkv = 0; // attn: KV heads, query heads per KV head, mask pattern
    int         r   = 0;
    int         mask = 0;
    int64_t     cols = 1; // mv, glu: rows of x, attn: query tokens
};

// command line: only cases of these kinds and weight types, e.g. "test-amp-mv layer q4_0 iq4_nl"
static std::vector<std::string> only;

static bool wanted(const test_def & c) {
    bool kind = true, type = true, has_kind = false, has_type = false;
    for (const std::string & o : only) {
        if (o == "mv" || o == "glu" || o == "layer" || o == "attn" || o == "moe") {
            has_kind = has_kind || o == c.kind;
            kind = false;
        } else {
            has_type = has_type || o == ggml_type_name(c.type);
            type = false;
        }
    }
    return (kind || has_kind) && (type || has_type);
}

static std::vector<test_def> all_cases();

static std::vector<test_def> cases() {
    std::vector<test_def> out;
    for (const test_def & c : all_cases()) {
        if (wanted(c)) {
            out.push_back(c);
        }
    }
    return out;
}

static std::vector<test_def> all_cases() {
    std::vector<test_def> out;
    for (ggml_type t : { GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL,
                         GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S }) {
        for (int64_t K : { 256, 1024, 3072, 3584, 5120, 18944 }) {
            out.push_back({ "mv",  t, K, K > 8192 ? 512 : 1024, 0, false });
        }
        out.push_back({ "mv",  t, 3584, 777,  0, true  });
        out.push_back({ "glu", t, 3584, 2048, 0, false });
        out.push_back({ "glu", t, 5120, 1024, 0, false });
        out.push_back({ "layer", t, 1024, 2816, GGML_ROPE_TYPE_NORMAL, false });
        out.push_back({ "layer", t, 3584, 4608, GGML_ROPE_TYPE_NEOX,   true  });
    }
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }) {
        for (ggml_type g : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }) {
            if (g != t) {
                out.push_back({ "glu",   t, 5120, 1024, 0, false, g });
                out.push_back({ "layer", t, 1024, 2816, GGML_ROPE_TYPE_NORMAL, false, g });
            }
        }
    }
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }) {
        for (int64_t n : { 2, 3, 4, 5, 8 }) {
            out.push_back({ "mv",  t, 3584, 1000, 0, n % 2 == 0, GGML_TYPE_COUNT, 0, 0, 0, n });
            out.push_back({ "mv",  t, n == 3 ? 18944 : 1280, 512, 0, false, GGML_TYPE_COUNT, 0, 0, 0, n });
            out.push_back({ "glu", t, 3072, 1024, 0, false, GGML_TYPE_COUNT, 0, 0, 0, n });
        }
        for (int64_t n : { 64, 200, 512 }) {
            out.push_back({ "mv",  t, 3584, 1000, 0, false, GGML_TYPE_COUNT, 0, 0, 0, n });
            out.push_back({ "mv",  t, n == 200 ? 18944 : 1280, 300, 0, false, GGML_TYPE_COUNT, 0, 0, 0, n });
        }
    }
    for (int64_t n : { 2, 3, 4, 5, 8 }) {
        out.push_back({ "mv",  GGML_TYPE_Q8_0, 3584, 1000, 0, n % 2 == 0, GGML_TYPE_COUNT, 0, 0, 0, n });
        out.push_back({ "mv",  GGML_TYPE_Q8_0, n == 3 ? 18944 : 1280, n == 4 ? 4608 : n == 5 ? 6000 : 1500, 0, false, GGML_TYPE_COUNT, 0, 0, 0, n });
        out.push_back({ "glu", GGML_TYPE_Q8_0, 3072, 1024, 0, false, GGML_TYPE_COUNT, 0, 0, 0, n });
    }
    for (ggml_type t : { GGML_TYPE_Q6_K, GGML_TYPE_Q3_K }) { // weights with a scale per 16 values
        out.push_back({ "mv", t, 1280,  6100, 0, false, GGML_TYPE_COUNT, 0, 0, 0, 1000 });
        out.push_back({ "mv", t, 2048,  6144, 0, false, GGML_TYPE_COUNT, 0, 0, 0, 512  });
        out.push_back({ "mv", t, 18944, 1537, 0, false, GGML_TYPE_COUNT, 0, 0, 0, 897  });
    }
    for (int64_t n : { 1000, 1024 }) { // enough blocks for the two-group kernel (amp-mm2.cuh), odd and even numbers of superblocks
        for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K }) {
            out.push_back({ "mv", t, n == 1000 ? 1280 : 2048, n == 1000 ? 6100 : 6144, 0, false, GGML_TYPE_COUNT, 0, 0, 0, n });
        }
    }
    const int heads[][2] = { { 4, 7 }, { 8, 3 }, { 8, 4 }, { 2, 8 }, { 1, 1 }, { 16, 1 }, { 32, 1 }, { 3, 5 } };
    int m = 0;
    for (int64_t n : { 1, 2, 3, 4, 8 }) { // few rows: gates and small projections
        for (int64_t rows : { 1, 48, 300 }) {
            out.push_back({ "mv", GGML_TYPE_Q8_0, rows == 300 ? 2048 : 5120, rows, 0, false, GGML_TYPE_COUNT, 0, 0, 0, n });
        }
    }
    for (int64_t D : { 64, 128 }) {
        for (int64_t cells : { 256, 1024, 7424, 20480 }) {
            for (const auto & h : heads) {
                out.push_back({ "attn", GGML_TYPE_F16, D, cells, 0, false, GGML_TYPE_COUNT, h[0], h[1], m++ % 4 });
            }
        }
    }
    for (int64_t D : { 64, 128, 256 }) {
        for (int64_t cells : { 256, 1280, 8192 }) {
            for (int64_t n : { 96, 128, 333, 1024 }) {
                const auto & h = heads[m % 8];
                out.push_back({ "attn", GGML_TYPE_F16, D, cells, 0, false, GGML_TYPE_COUNT, h[0], h[1] > 1 ? h[1] : 2, m % 4, n });
                ++m;
            }
        }
    }
    for (int64_t cells : { 256, 5000 }) { // attention, then its output projection
        for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
            for (const auto & h : heads) {
                if (h[0]*h[1] % 4 == 0) {
                    out.push_back({ "attn", GGML_TYPE_F16, h[0] == 8 ? 64 : 128, cells, 0, false, t, h[0], h[1], m++ % 4 });
                }
            }
        }
    }
    for (int64_t n : { 1, 2, 3, 4, 8 }) {
        for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
            const bool big = n == 1 || n == 3 || n == 4;
            out.push_back({ "moe", t, big ? 2048 : 1024, big ? 768 : 512, 0, false, n == 1 && t == GGML_TYPE_Q4_K ? GGML_TYPE_Q6_K : t, big ? 128 : 64, 0, 0, n });
        }
    }
    // prompts: about 8, 25, 64 and 128 tokens per expert; the down projection in the same type, in one with its own kernel, in one without
    const ggml_type prompt[][2] = { { GGML_TYPE_Q4_K, GGML_TYPE_Q4_K }, { GGML_TYPE_Q5_K, GGML_TYPE_Q5_K }, { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K }, { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K } };
    for (int64_t n : { 64, 200, 512, 1024 }) {
        for (const auto & t : prompt) {
            out.push_back({ "moe", t[0], 1024, 512, 0, false, t[1], 64, 0, 0, n });
        }
    }
    return out;
}

struct leaves {
    std::map<std::string, std::vector<float>> f;
};

static const std::vector<float> & gen(leaves & l, const std::string & name, size_t n, unsigned seed, float scale, float mean = 0.0f) {
    auto & v = l.f[name];
    if (v.empty()) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(mean, scale);
        v.resize(n);
        for (float & x : v) {
            x = nd(rng);
        }
    }
    return v;
}

// builds and runs the case; exact: weights dequantized to F32
static std::vector<std::vector<float>> run(ggml_backend_t backend, const test_def & c, bool exact) {
    leaves l;
    ggml_init_params pw = { ggml_tensor_overhead()*64, nullptr, true };
    ggml_context * cw = ggml_init(pw);
    ggml_init_params pg = { ggml_tensor_overhead()*256 + ggml_graph_overhead(), nullptr, true };
    ggml_context * cg = ggml_init(pg);

    struct init { ggml_tensor * t; std::vector<char> data; };
    std::vector<init> inits;
    unsigned seed = 100;
    auto weight = [&](const char * name, int64_t K, int64_t rows_one, int64_t n_expert = 1) {
        const bool other = strcmp(name, c.kind == "moe" ? "down" : c.kind == "attn" ? "wo" : "gate") == 0;
        const ggml_type type = other && c.gate != GGML_TYPE_COUNT ? c.gate : c.type;
        const int64_t rows = rows_one*n_expert;
        std::vector<char> q(ggml_row_size(type, K)*rows);
        // the codebook search is slow: 61 rows, repeated
        const bool cb = type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S;
        // experts: 4099 rows (a prime), repeated, so no two experts have the same rows in the same places
        const int64_t nq = cb ? std::min<int64_t>(rows, 61) : n_expert > 1 ? std::min<int64_t>(rows, 4099) : rows;
        const auto & v = gen(l, name, K*nq, ++seed, 0.02f);
        const std::vector<float> im(cb ? K : 0, 1.0f);
        const int nt = std::max(1, (int) std::thread::hardware_concurrency()/2);
        std::vector<std::thread> th;
        ggml_quantize_init(type);
        for (int i = 0; i < nt; ++i) {
            th.emplace_back([&, i] {
                const int64_t r0 = nq*i/nt, r1 = nq*(i + 1)/nt;
                if (r1 > r0) {
                    ggml_quantize_chunk(type, v.data(), q.data(), r0*K, r1 - r0, K, cb ? im.data() : nullptr);
                }
            });
        }
        for (auto & t : th) { t.join(); }
        for (int64_t i = nq; i < rows; ++i) {
            memcpy(q.data() + i*ggml_row_size(type, K), q.data() + (i % nq)*ggml_row_size(type, K), ggml_row_size(type, K));
        }
        ggml_tensor * t = n_expert > 1 ? ggml_new_tensor_3d(cw, exact ? GGML_TYPE_F32 : type, K, rows_one, n_expert) :
                                         ggml_new_tensor_2d(cw, exact ? GGML_TYPE_F32 : type, K, rows);
        if (exact) {
            std::vector<char> f(K*rows*sizeof(float));
            ggml_get_type_traits(type)->to_float(q.data(), (float *) f.data(), K*rows);
            inits.push_back({ t, std::move(f) });
        } else {
            inits.push_back({ t, std::move(q) });
        }
        return t;
    };
    auto vec = [&](const char * name, int64_t n, float scale, float mean = 0.0f, int64_t cols = 1) {
        const auto & v = gen(l, name, n*cols, ++seed, scale, mean);
        ggml_tensor * t = ggml_new_tensor_2d(cw, GGML_TYPE_F32, n, cols);
        inits.push_back({ t, std::vector<char>((const char *) v.data(), (const char *) (v.data() + n*cols)) });
        return t;
    };

    ggml_cgraph * gf = ggml_new_graph(cg);
    std::vector<ggml_tensor *> outs;
    std::vector<ggml_tensor *> kv;
    if (c.kind == "mv") {
        ggml_tensor * y = ggml_mul_mat(cg, weight("w", c.K, c.rows), vec("x", c.K, 1.0f, 0.0f, c.cols));
        if (c.bias) {
            y = ggml_add(cg, y, vec("b", c.rows, 0.5f));
        }
        ggml_build_forward_expand(gf, y);
        outs = { y };
    } else if (c.kind == "glu") {
        ggml_tensor * x  = vec("x", c.K, 1.0f, 0.0f, c.cols);
        ggml_tensor * up = ggml_mul_mat(cg, weight("up", c.K, c.rows), x);
        ggml_tensor * gt = ggml_mul_mat(cg, weight("gate", c.K, c.rows), x);
        ggml_tensor * y  = ggml_swiglu_split(cg, gt, up);
        ggml_build_forward_expand(gf, y);
        outs = { y };
    } else if (c.kind == "attn") {
        const int64_t D = c.K, H = (int64_t) c.hkv*c.r, n = c.rows;
        ggml_tensor * p[2];
        for (int i = 0; i < 2; ++i) { // [D, KV heads, cells], as the KV cache lies in memory
            const auto & v = gen(l, i == 0 ? "k" : "v", D*c.hkv*n, ++seed, 1.0f);
            std::vector<ggml_fp16_t> h(v.size());
            ggml_fp32_to_fp16_row(v.data(), h.data(), v.size());
            ggml_tensor * t = ggml_new_tensor_3d(cw, exact ? GGML_TYPE_F32 : GGML_TYPE_F16, D, c.hkv, n);
            if (exact) {
                std::vector<char> f(v.size()*sizeof(float));
                ggml_fp16_to_fp32_row(h.data(), (float *) f.data(), h.size());
                inits.push_back({ t, std::move(f) });
            } else {
                inits.push_back({ t, std::vector<char>((const char *) h.data(), (const char *) (h.data() + h.size())) });
            }
            p[i] = ggml_permute(cg, t, 0, 2, 1, 3);
        }
        const int64_t T = c.cols;
        const auto & qv = gen(l, "q", D*H*T, ++seed, 1.5f);
        ggml_tensor * q = ggml_new_tensor_3d(cw, GGML_TYPE_F32, D, T, H);
        inits.push_back({ q, std::vector<char>((const char *) qv.data(), (const char *) (qv.data() + D*H*T)) });
        std::vector<float> mv(n*T);
        for (int64_t t = 0; t < T; ++t) { // 0: causal, 1: half of the cells and holes, 2: one cell, 3: all
            for (int64_t i = 0; i < n; ++i) {
                const bool hidden = c.mask == 0 ? i >= n - n/40 - (T - 1 - t) && i > 0 : c.mask == 1 ? i < n/2 || i % 7 == 3 : c.mask == 2 ? i != (n/3 + t) % n : false;
                mv[t*n + i] = hidden ? -INFINITY : 0.0f;
            }
        }
        std::vector<ggml_fp16_t> mh(n*T);
        ggml_fp32_to_fp16_row(mv.data(), mh.data(), n*T);
        ggml_tensor * m = ggml_new_tensor_2d(cw, GGML_TYPE_F16, n, T);
        inits.push_back({ m, std::vector<char>((const char *) mh.data(), (const char *) (mh.data() + n*T)) });
        ggml_tensor * y = ggml_flash_attn_ext(cg, q, p[0], p[1], m, 1.0f/sqrtf((float) D), 0.0f, 0.0f);
        ggml_prec_set_acc(y, GGML_PREC_F32);
        ggml_build_forward_expand(gf, y);
        outs = { y };
        if (c.gate != GGML_TYPE_COUNT) {
            ggml_tensor * o = ggml_mul_mat(cg, weight("wo", D*H, 1024), ggml_reshape_2d(cg, y, D*H, T));
            ggml_build_forward_expand(gf, o);
            outs.push_back(o);
        }
    } else if (c.kind == "moe") {
        const int64_t E = c.hkv, T = c.cols, top = 8;
        ggml_tensor * h  = vec("h", c.K, 1.0f, 0.0f, T);
        ggml_tensor * n1 = ggml_mul(cg, ggml_rms_norm(cg, h, 1e-6f), vec("g1", c.K, 0.2f, 1.0f));
        ggml_tensor * rs = ggml_scale(cg, h, 0.01f); // a small residual, so that the experts' error shows
        ggml_build_forward_expand(gf, rs);
        ggml_build_forward_expand(gf, n1);
        const auto & rv = gen(l, "router", c.K*E, ++seed, 0.05f);
        ggml_tensor * router = ggml_new_tensor_2d(cw, GGML_TYPE_F32, c.K, E);
        inits.push_back({ router, std::vector<char>((const char *) rv.data(), (const char *) (rv.data() + c.K*E)) });
        ggml_tensor * probs = ggml_soft_max(cg, ggml_mul_mat(cg, router, n1));
        ggml_tensor * sel   = ggml_argsort_top_k(cg, probs, top);
        ggml_tensor * w     = ggml_get_rows(cg, ggml_reshape_3d(cg, probs, 1, E, T), sel);
        w = ggml_reshape_2d(cg, w, top, T);
        w = ggml_div(cg, w, ggml_clamp(cg, ggml_sum_rows(cg, w), 6.103515625e-5f, INFINITY));
        w = ggml_reshape_3d(cg, w, 1, top, T);
        ggml_build_forward_expand(gf, w);
        ggml_tensor * x  = ggml_reshape_3d(cg, n1, c.K, 1, T);
        ggml_tensor * up = ggml_mul_mat_id(cg, weight("up", c.K, c.rows, E), x, sel);
        ggml_tensor * gt = ggml_mul_mat_id(cg, weight("gate", c.K, c.rows, E), x, sel);
        ggml_tensor * dn = ggml_mul_mat_id(cg, weight("down", c.rows, c.K, E), ggml_swiglu_split(cg, gt, up), sel);
        ggml_tensor * ex = ggml_mul(cg, dn, w);
        ggml_build_forward_expand(gf, ex);
        ggml_tensor * sum;
        if (T <= 8) { // as llm_graph_context::build_moe_ffn
            sum = ggml_reshape_2d(cg, ggml_sum_rows(cg, ggml_cont(cg, ggml_permute(cg, ex, 1, 0, 2, 3))), c.K, T);
        } else {
            ggml_tensor * part[8];
            for (int64_t i = 0; i < top; ++i) {
                part[i] = ggml_view_2d(cg, ex, c.K, T, ex->nb[2], i*ex->nb[1]);
                ggml_build_forward_expand(gf, part[i]);
            }
            sum = part[0];
            for (int64_t i = 1; i < top; ++i) {
                sum = ggml_add(cg, sum, part[i]);
                ggml_build_forward_expand(gf, sum);
            }
        }
        ggml_tensor * y = ggml_add(cg, sum, rs);
        ggml_build_forward_expand(gf, y);
        outs = { y };
    } else {
        const int64_t D = 128, H = c.K/D, G = H/4, ffn = c.rows, cells = 16;
        ggml_tensor * r0 = vec("r0", c.K, 1.0f);
        ggml_tensor * o  = ggml_add(cg, ggml_mul_mat(cg, weight("wo", c.K, c.K), vec("a", c.K, 1.0f)), r0);
        ggml_tensor * n1 = ggml_mul(cg, ggml_rms_norm(cg, o, 1e-6f), vec("g1", c.K, 0.2f, 1.0f));
        ggml_tensor * up = ggml_mul_mat(cg, weight("up", c.K, ffn), n1);
        ggml_tensor * gt = ggml_mul_mat(cg, weight("gate", c.K, ffn), n1);
        ggml_tensor * gl = ggml_swiglu_split(cg, gt, up);
        ggml_tensor * dn = ggml_add(cg, ggml_mul_mat(cg, weight("down", ffn, c.K), gl), o);
        ggml_tensor * n2 = ggml_mul(cg, ggml_rms_norm(cg, dn, 1e-6f), vec("g2", c.K, 0.2f, 1.0f));
        ggml_build_forward_expand(gf, n2);
        const int64_t rows[3] = { D*H, D*G, D*G };
        const char *  nm[3]   = { "wq", "wk", "wv" };
        const char *  bn[3]   = { "bq", "bk", "bv" };
        ggml_tensor * p[3];
        for (int i = 0; i < 3; ++i) {
            p[i] = ggml_mul_mat(cg, weight(nm[i], c.K, rows[i]), n2);
            if (c.bias) {
                p[i] = ggml_add(cg, p[i], vec(bn[i], rows[i], 0.5f));
            }
            ggml_build_forward_expand(gf, p[i]);
        }
        ggml_tensor * pos = ggml_new_tensor_1d(cw, GGML_TYPE_I32, 1);
        const int32_t pv = 1234;
        inits.push_back({ pos, std::vector<char>((const char *) &pv, (const char *) (&pv + 1)) });
        ggml_tensor * idx = ggml_new_tensor_1d(cw, GGML_TYPE_I64, 1);
        const int64_t iv = 5;
        inits.push_back({ idx, std::vector<char>((const char *) &iv, (const char *) (&iv + 1)) });
        ggml_tensor * q = ggml_rope_ext(cg, ggml_reshape_3d(cg, p[0], D, H, 1), pos, nullptr, D, c.rope, 32768, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * k = ggml_rope_ext(cg, ggml_reshape_3d(cg, p[1], D, G, 1), pos, nullptr, D, c.rope, 32768, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_build_forward_expand(gf, q);
        for (int i = 0; i < 2; ++i) {
            ggml_tensor * cache = ggml_new_tensor_2d(cw, GGML_TYPE_F16, D*G, cells);
            inits.push_back({ cache, std::vector<char>(ggml_nbytes(cache), 0) });
            kv.push_back(cache);
            ggml_build_forward_expand(gf, ggml_set_rows(cg, cache, ggml_reshape_2d(cg, i == 0 ? k : p[2], D*G, 1), idx));
        }
        outs = { o, dn, q };
    }
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, backend);
    ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (auto & i : inits) {
        ggml_backend_tensor_set(i.t, i.data.data(), 0, i.data.size());
    }
    ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(cg, backend);
    // twice: the second run replays a captured CUDA graph where those are used
    for (int rep = 0; rep < 3; ++rep) {
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "graph compute failed\n");
            exit(3);
        }
    }
    std::vector<std::vector<float>> res;
    for (ggml_tensor * t : outs) {
        std::vector<float> v(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
        res.push_back(std::move(v));
    }
    for (ggml_tensor * t : kv) {
        std::vector<ggml_fp16_t> h(ggml_nelements(t));
        ggml_backend_tensor_get(t, h.data(), 0, ggml_nbytes(t));
        std::vector<float> v(h.size());
        ggml_fp16_to_fp32_row(h.data(), v.data(), h.size());
        res.push_back(std::move(v));
    }
    if (bg) {
        ggml_backend_buffer_free(bg);
    }
    ggml_backend_buffer_free(bw);
    ggml_free(cg);
    ggml_free(cw);
    return res;
}

static int g_engaged = 0, g_expert_sum = 0;
static void log_cb(ggml_log_level level, const char * text, void *) {
    if (strstr(text, "[AMP_M") || strstr(text, "[AMP_ATTN]") || strstr(text, "[AMP_FA]") || strstr(text, "[AMP_Q8S]")) {
        ++g_engaged;
        g_expert_sum += strstr(text, "weighted sum") != nullptr;
        fputs(text, stderr);
    } else if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static ggml_backend_dev_t gpu() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && strncmp(ggml_backend_dev_name(d), "CUDA", 4) == 0) {
            return d;
        }
    }
    return nullptr;
}

// all cases in a forked child; results come back through a file
static bool child(const char * amp, const char * path, int & engaged, int & expert_sum) {
    fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
        if (amp) {
            setenv("GGML_CUDA_AMP_MV", amp, 1);
            setenv("GGML_CUDA_AMP_MT", amp, 1);
            setenv("GGML_CUDA_AMP_MM", amp, 1);
            setenv("GGML_CUDA_AMP_ATTN", amp, 1);
            setenv("GGML_CUDA_AMP_FA", amp, 1);
            setenv("GGML_CUDA_AMP_Q8S", amp, 1);
            setenv("GGML_CUDA_AMP_MQ8", amp, 1);
            setenv("GGML_CUDA_AMP_ME", amp, 1);
            setenv("GGML_CUDA_AMP_MX", amp, 1);
            setenv("GGML_CUDA_ROUTERT_V2", amp, 1);
            setenv("GGML_CUDA_NARROW_MMVF", amp, 1);
        }
        ggml_log_set(log_cb, nullptr);
        ggml_backend_dev_t dev = gpu();
        if (!dev) {
            _exit(77);
        }
        ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
        FILE * f = fopen(path, "wb");
        for (const test_def & c : cases()) {
            for (const auto & v : run(b, c, false)) {
                fwrite(v.data(), sizeof(float), v.size(), f);
            }
        }
        fwrite(&g_expert_sum, sizeof(int), 1, f);
        fwrite(&g_engaged, sizeof(int), 1, f);
        fclose(f);
        ggml_backend_free(b);
        _exit(0);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    if (WIFEXITED(st) && WEXITSTATUS(st) == 77) {
        printf("test-amp-mv: no CUDA device, skipped\n");
        exit(0);
    }
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        printf("child failed (%d)\n", st);
        return false;
    }
    FILE * f = fopen(path, "rb");
    fseek(f, -2*(long) sizeof(int), SEEK_END);
    const bool ok = fread(&expert_sum, sizeof(int), 1, f) == 1 && fread(&engaged, sizeof(int), 1, f) == 1;
    fclose(f);
    return ok;
}

int main(int argc, char ** argv) {
    only.assign(argv + 1, argv + argc);
    const std::string dir = getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp";
    const std::string f0 = dir + "/test-amp-mv-old." + std::to_string(getpid()), f1 = dir + "/test-amp-mv-new." + std::to_string(getpid());
    int e0 = 0, e1 = 0, s0 = 0, s1 = 0;
    // the GPU children first: the parent must not have touched CUDA before fork
    const bool ok0 = child("0", f0.c_str(), e0, s0), ok1 = child(nullptr, f1.c_str(), e1, s1);
    if (!ok0 || !ok1) {
        return 1;
    }
    FILE * a = fopen(f0.c_str(), "rb");
    FILE * b = fopen(f1.c_str(), "rb");
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, std::max(1, (int) std::thread::hardware_concurrency()/2));
    int bad = 0, n = 0, nl = 0;
    double lsum = 0;
    printf("%-6s %-6s %-6s %6s %6s %-6s | NMSE against the exact result: old path   new path   new/old | CPU backend\n", "case", "type", "gate", "K", "rows", "out");
    for (const test_def & c : cases()) {
        const auto ref = run(cpu, c, true);
        const auto cq  = run(cpu, c, false);
        const char * names[5] = { c.kind == "layer" ? "o" : "y", c.kind == "attn" ? "wo" : "down", "q", "k", "v" };
        for (size_t i = 0; i < ref.size(); ++i) {
            std::vector<float> o(ref[i].size()), w(ref[i].size());
            if (fread(o.data(), sizeof(float), o.size(), a) != o.size() || fread(w.data(), sizeof(float), w.size(), b) != w.size()) {
                printf("short result file\n");
                return 1;
            }
            double nr = 0, eo = 0, en = 0, ec = 0;
            for (size_t j = 0; j < o.size(); ++j) {
                const double r = ref[i][j];
                nr += r*r;
                eo += (o[j] - r)*(o[j] - r);
                en += (w[j] - r)*(w[j] - r);
                ec += (cq[i][j] - r)*(cq[i][j] - r);
            }
            const bool layer = c.kind == "layer" || c.kind == "moe" || (c.kind == "attn" && i == 1);
            // several rows of Q8_0 weights: the old path reads the activation as F32, the new one as F16 (the CPU's 8-bit rows give about 1e-5)
            const double slack = c.type == GGML_TYPE_Q8_0 && c.cols > 1 ? 1e-6 : 1e-12;
            // codebook types have 61 different rows only, so their mean error moves more
            const bool cb = c.type == GGML_TYPE_IQ2_XXS || c.type == GGML_TYPE_IQ2_XS || c.type == GGML_TYPE_IQ2_S || c.type == GGML_TYPE_IQ3_XXS || c.type == GGML_TYPE_IQ3_S;
            const bool ok = std::isfinite(en) && en <= eo*(layer ? (cb ? 2.0 : 1.5) : c.kind == "attn" ? 1.25 : cb ? 1.05 : 1.01) + slack*nr;
            if (layer && eo > 0 && en > 0) {
                lsum += std::log(en/eo);
                ++nl;
            }
            bad += !ok;
            ++n;
            const std::string h = c.kind == "attn" ? std::to_string(c.hkv) + "x" + std::to_string(c.r) + (c.mask == 3 ? "" : "m" + std::to_string(c.mask)) + (c.cols > 1 ? "t" + std::to_string(c.cols) : "") : c.cols > 1 ? names[i] + ("x" + std::to_string(c.cols)) : names[i];
            printf("%-6s %-6s %-6s %6lld %6lld %-6s | %34.3e %10.3e %9.4f | %10.3e %s\n", c.kind.c_str(), ggml_type_name(c.type),
                    c.gate == GGML_TYPE_COUNT ? "" : ggml_type_name(c.gate), (long long) c.K, (long long) c.rows,
                    h.c_str(), eo/nr, en/nr, eo > 0 ? en/eo : 0.0, ec/nr, ok ? "" : "FAIL");
        }
    }
    fclose(a);
    fclose(b);
    remove(f0.c_str());
    remove(f1.c_str());
    ggml_backend_free(cpu);
    const double gm = std::exp(lsum/std::max(nl, 1));
    printf("layer outputs: geometric mean of new/old %.4f over %d%s\n", gm, nl, gm > 1.03 ? " FAIL" : "");
    bad += gm > 1.03;
    printf("engage lines: old %d, new %d\n", e0, e1);
    if (e0 != 0) {
        printf("FAIL: the switch did not turn the path off\n");
        ++bad;
    }
    const auto all = cases();
    if (e1 != 0 && s1 == 0 && std::any_of(all.begin(), all.end(), [](const test_def & c) { return c.kind == "moe" && c.cols <= 8; })) {
        printf("FAIL: the experts' down projection and their weighted sum did not run in one launch\n");
        ++bad;
    }
    if (e1 == 0) {
        printf("note: the path did not engage (not an Ampere card, or LLAMA_DEFAULTS=legacy)\n");
    }
    printf("%d of %d outputs ok\n", n - bad, n);
    return bad ? 1 : 0;
}
#endif
