// GH #244: EXL3 int8-activation kernels against an independent fp64 oracle, per tensor type.
//
// The existing GPU oracle (test-exl3-buun-cpu --gpu) feeds uniform activations without outliers, accepts
// rel L2 < 1e-2 and skips EXL3_MIX blobs on the GPU. The existing dense-batch test only compares a kernel with
// itself. This test reports the rel L2 error of every width and path against an fp64 decode of the same stream
// bits (own scalar oracle), with Gaussian and massive-outlier activations, for M = 1 / 8 / 13, dense,
// grouped (mul_mat_id) and EXL3_MIX blobs, and prints a table so a broken width stands out.
//
// GGML_EXL3_INT8 is read once per process: run it four times (unset, 0, 1, 2).
// Exit 77 without a supporting GPU. Exit 1 when a row is above its bound.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "test-exl3-gpu-common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static float half_round(float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); }
static float half_bits(unsigned x) { return ggml_fp16_to_fp32(ggml_fp16_t(x)); }

// mul1 codebook (cb = 2), from the stream bits as in the CPU oracle
static float codebook_mul1(unsigned x) {
    x *= 0x83dcd12du;
    unsigned s = 0x6400;
    for (int i = 0; i < 4; ++i) s += (x >> (8*i)) & 255;
    return half_round(std::fma(half_bits(s), half_bits(0x1eee), half_bits(0xc931)));
}

static void had128(float * x, int n) {
    for (int b = 0; b < n; b += 128)
        for (int d = 1; d < 128; d *= 2)
            for (int i = 0; i < 128; i += 2*d)
                for (int j = 0; j < d; ++j) {
                    const float a = x[b+i+j], z = x[b+i+j+d];
                    x[b+i+j] = a+z;
                    x[b+i+j+d] = a-z;
                }
}

static unsigned tile_window(const unsigned char * tile, int k2, int t) {
    const int total = 128*k2;
    unsigned window = 0;
    const int end = (t/2)*k2 + (t%2 ? k2 : k2/2) + total;
    for (int b = 0; b < 16; ++b) {
        const int p = (end-1-b) % total;
        const int bit = (p/32)*32 + 31-p%32;
        window |= unsigned((tile[bit/8] >> (bit%8)) & 1) << b;
    }
    return window;
}

static void decode_tile(const unsigned char * tile, int k2, float * out, int stride) {
    for (int t = 0; t < 256; ++t) {
        const unsigned window = tile_window(tile, k2, t);
        const int lane = t/8, j = t%8;
        const int row = (lane%4)*2 + j%2 + ((j&2) ? 8 : 0);
        const int col = lane/4 + ((j&4) ? 8 : 0);
        out[col*stride + row] = codebook_mul1(window);
    }
}

static int g_mode = -1;     // GGML_EXL3_INT8 as parsed (-1 = unset)
static bool g_ok = true;
static unsigned g_rng = 20261222;
static unsigned next_u() { g_rng = g_rng*1664525u + 1013904223u; return g_rng; }
static std::mt19937 g_gen(244);

// activations: profile 0 = N(0,1); profile 1 = N(0,1) with 4 massive channels (x60) per 2048, like LLM outliers
static void fill_input(std::vector<float> & v, int k, int profile) {
    std::normal_distribution<float> nd(0.f, 1.f);
    for (size_t i = 0; i < v.size(); ++i) {
        float x = nd(g_gen);
        if (profile == 1 && (i % k) % 512 == 7) x *= 60.f;
        v[i] = x;
    }
}

// bound on rel L2: residual / fp16 paths vs plain int8 activations
static double bound_for(int k2, bool head) {
    const bool bits78 = k2 >= 14;
    bool resid;
    if (g_mode == 0 || g_mode == 1) resid = true;     // mode 0 is fp16 gemv: tight too
    else if (g_mode == 2) resid = head;
    else resid = head || bits78;
    return resid ? 3e-3 : 3e-2;
}

static void report(const char * kind, int k2, int m, int profile, int k, int n, double rel, double bound, bool head) {
    const bool ok = std::isfinite(rel) && rel < bound;
    g_ok &= ok;
    printf("INT8=%d %-8s K=%.1f m=%-2d act=%-7s k=%d n=%d%s rel_l2=%.3e bound=%.0e %s\n", g_mode, kind, k2/2.0, m,
            profile ? "outlier" : "gauss", k, n, head ? " head" : "", rel, bound, ok ? "ok" : "FAIL");
    fflush(stdout);
}

static double rel_l2(const std::vector<float> & a, const std::vector<float> & r, const size_t b, const size_t e) {
    double err2 = 0, ref2 = 0;
    for (size_t i = b; i < e; ++i) {
        const double d = double(a[i]) - r[i];
        err2 += d*d;
        ref2 += double(r[i])*r[i];
    }
    return std::sqrt(err2/std::max(ref2, 1e-30));
}

constexpr float NORM = 0.088388347648f;

// reference for one (input row, expert) pair: out[n]
static void ref_row(const float * in, const ggml_fp16_t * signs, const ggml_fp16_t * scales, const float * w,
        int k, int n, float * out) {
    std::vector<float> xr(k);
    for (int i = 0; i < k; ++i) xr[i] = in[i]*half_bits(signs[i]);
    had128(xr.data(), k);
    for (auto & v : xr) v = half_round(v*NORM);
    for (int c = 0; c < n; ++c) {
        double sum = 0;
        for (int i = 0; i < k; ++i) sum += double(xr[i])*w[size_t(c)*k + i];
        out[c] = float(sum);
    }
    had128(out, n);
    for (int c = 0; c < n; ++c) out[c] = out[c]*NORM*half_bits(scales[c]);
}

static void make_aux(std::vector<ggml_fp16_t> & signs, std::vector<ggml_fp16_t> & scales, int k, int n, int e_count) {
    signs.resize(size_t(k)*e_count);
    scales.resize(size_t(n)*e_count);
    for (size_t i = 0; i < signs.size(); ++i) signs[i] = ggml_fp32_to_fp16((next_u() >> 30) ? 1.f : -1.f);
    for (size_t i = 0; i < scales.size(); ++i) scales[i] = ggml_fp32_to_fp16(((i%7) ? 1.f : -1.f)*(0.05f + float(i%11)*0.01f));
}

static void decode_weights(const std::vector<unsigned char> & packed, size_t base, int k2, int k, int n, float * w) {
    for (int nt = 0; nt < n/16; ++nt) for (int kt = 0; kt < k/16; ++kt)
        decode_tile(packed.data() + base + size_t(nt*(k/16)+kt)*16*k2, k2, w + size_t(nt*16)*k + kt*16, k);
}

// dense mul_mat: m rows
static void run_dense(ggml_backend_t backend, int k2, int m, int profile, int k, int n, bool head) {
    auto * ctx = ggml_init({4*1024*1024, nullptr, true});
    auto * w = ggml_new_tensor_3d(ctx, ggml_exl3_nt_type_half_bits(k2, 2), k, n, 1);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    auto * suh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, 1);
    auto * svh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, 1);
    ggml_set_name(w, head ? "output.weight" : "blk.0.ffn_up.weight");
    auto * y = ggml_mul_mat(ctx, w, x);
    y->src[2] = svh; y->src[3] = suh;
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    if (!ggml_backend_supports_op(backend, y)) {
        printf("INT8=%d dense K=%.1f m=%d unsupported\n", g_mode, k2/2.0, m);
        ggml_free(ctx);
        return;
    }
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<unsigned char> packed(ggml_nbytes(w));
    for (auto & b : packed) b = next_u() >> 24;
    std::vector<float> in(size_t(k)*m), wt(size_t(k)*n), ref(size_t(n)*m), act(ref.size());
    fill_input(in, k, profile);
    std::vector<ggml_fp16_t> signs, scales;
    make_aux(signs, scales, k, n, 1);
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(suh, signs.data(), 0, ggml_nbytes(suh));
    ggml_backend_tensor_set(svh, scales.data(), 0, ggml_nbytes(svh));
    decode_weights(packed, 0, k2, k, n, wt.data());
    for (int r = 0; r < m; ++r) ref_row(in.data() + size_t(r)*k, signs.data(), scales.data(), wt.data(), k, n, ref.data() + size_t(r)*n);
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, act.data(), 0, ggml_nbytes(y));
    report("dense", k2, m, profile, k, n, rel_l2(act, ref, 0, ref.size()), bound_for(k2, head), head);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// grouped mul_mat_id (MoE decode / small batch): 3 experts of one width, tokens = m, top-k = 2
static void run_grouped(ggml_backend_t backend, int k2, int tokens, int profile, int k, int n) {
    constexpr int experts = 3, topk = 2;
    auto * ctx = ggml_init({4*1024*1024, nullptr, true});
    auto * w = ggml_new_tensor_3d(ctx, ggml_exl3_nt_type_half_bits(k2, 2), k, n, experts);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, tokens);
    auto * suh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, experts);
    auto * svh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, experts);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, topk, tokens);
    ggml_set_name(w, "blk.0.ffn_up_exps.weight");
    auto * y = ggml_mul_mat_id(ctx, w, x, ids);
    y->src[3] = svh; y->src[4] = suh;
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    if (!ggml_backend_supports_op(backend, y)) {
        printf("INT8=%d grouped K=%.1f tokens=%d unsupported\n", g_mode, k2/2.0, tokens);
        ggml_free(ctx);
        return;
    }
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<unsigned char> packed(ggml_nbytes(w));
    for (auto & b : packed) b = next_u() >> 24;
    std::vector<float> in(size_t(k)*tokens), wt(size_t(experts)*k*n), ref(size_t(n)*topk*tokens), act(ref.size());
    fill_input(in, k, profile);
    std::vector<ggml_fp16_t> signs, scales;
    make_aux(signs, scales, k, n, experts);
    std::vector<int32_t> routes(size_t(topk)*tokens);
    for (size_t i = 0; i < routes.size(); ++i) routes[i] = int((i*2 + i/topk) % experts);
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(suh, signs.data(), 0, ggml_nbytes(suh));
    ggml_backend_tensor_set(svh, scales.data(), 0, ggml_nbytes(svh));
    ggml_backend_tensor_set(ids, routes.data(), 0, ggml_nbytes(ids));
    for (int e = 0; e < experts; ++e) decode_weights(packed, size_t(e)*w->nb[2], k2, k, n, wt.data() + size_t(e)*k*n);
    for (int t = 0; t < tokens; ++t) for (int s = 0; s < topk; ++s) {
        const int e = routes[t*topk + s];
        ref_row(in.data() + size_t(t)*k, signs.data() + size_t(e)*k, scales.data() + size_t(e)*n, wt.data() + size_t(e)*k*n, k, n,
                ref.data() + size_t(t*topk + s)*n);
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, act.data(), 0, ggml_nbytes(y));
    report("grouped", k2, tokens, profile, k, n, rel_l2(act, ref, 0, ref.size()), bound_for(k2, false), false);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// EXL3_MIX blob (the form the 3.50 bpw KFC experts use): per-expert error by width
static void run_mixblob(ggml_backend_t backend, int tokens, int profile, int k, int n) {
    const std::vector<int> widths{5, 4, 7, 2, 6, 5, 16, 8, 10, 12, 14};
    const int experts = int(widths.size()), topk = 3;
    std::vector<uint64_t> entries(experts);
    size_t bytes = ggml_exl3_mix_header_bytes(experts);
    for (int e = 0; e < experts; ++e) {
        entries[e] = (uint64_t(bytes) << 8) | uint64_t(widths[e]);
        bytes = (bytes + size_t(n/16)*(k/16)*16*widths[e] + 127) & ~size_t(127);
    }
    auto * ctx = ggml_init({4*1024*1024, nullptr, true});
    auto * blob = ggml_new_tensor_1d(ctx, GGML_TYPE_EXL3_MIX, bytes);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, tokens);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, topk, tokens);
    auto * suh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, experts);
    auto * svh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, experts);
    auto * y = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, topk, tokens);
    y->op = GGML_OP_MUL_MAT_ID;
    y->src[0] = blob; y->src[1] = x; y->src[2] = ids; y->src[3] = svh; y->src[4] = suh;
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    if (!ggml_backend_supports_op(backend, y)) {
        printf("INT8=%d mixblob tokens=%d unsupported by this backend\n", g_mode, tokens);
        ggml_free(ctx);
        return;
    }
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<unsigned char> packed(bytes);
    for (auto & v : packed) v = next_u() >> 24;
    ggml_exl3_mix_header head{GGML_EXL3_MIX_MAGIC, uint32_t(experts), uint32_t(k), uint32_t(n)};
    std::memcpy(packed.data(), &head, sizeof(head));
    std::memcpy(packed.data() + sizeof(head), entries.data(), entries.size()*sizeof(uint64_t));
    std::vector<ggml_fp16_t> signs, scales;
    make_aux(signs, scales, k, n, experts);
    std::vector<float> in(size_t(k)*tokens), wt(size_t(k)*n), ref(size_t(n)*topk*tokens), act(ref.size());
    fill_input(in, k, profile);
    std::vector<int32_t> routes(size_t(topk)*tokens);
    for (size_t i = 0; i < routes.size(); ++i) routes[i] = int((i*3 + i/topk) % experts);
    ggml_backend_tensor_set(blob, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(suh, signs.data(), 0, ggml_nbytes(suh));
    ggml_backend_tensor_set(svh, scales.data(), 0, ggml_nbytes(svh));
    ggml_backend_tensor_set(ids, routes.data(), 0, ggml_nbytes(ids));
    std::vector<std::vector<int>> by_width(17);
    for (int t = 0; t < tokens; ++t) for (int s = 0; s < topk; ++s) {
        const int e = routes[t*topk + s];
        decode_weights(packed, size_t(entries[e] >> 8), widths[e], k, n, wt.data());
        ref_row(in.data() + size_t(t)*k, signs.data() + size_t(e)*k, scales.data() + size_t(e)*n, wt.data(), k, n,
                ref.data() + size_t(t*topk + s)*n);
        by_width[widths[e]].push_back(t*topk + s);
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, act.data(), 0, ggml_nbytes(y));
    for (int k2 = 2; k2 <= 16; ++k2) {
        if (by_width[k2].empty()) continue;
        double err2 = 0, ref2 = 0;
        for (int row : by_width[k2]) for (int c = 0; c < n; ++c) {
            const size_t i = size_t(row)*n + c;
            const double d = double(act[i]) - ref[i];
            err2 += d*d; ref2 += double(ref[i])*ref[i];
        }
        report("mixblob", k2, tokens, profile, k, n, std::sqrt(err2/std::max(ref2, 1e-30)), bound_for(k2, false), false);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    if (const char * e = std::getenv("GGML_EXL3_INT8")) g_mode = std::atoi(e);
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_name("CUDA0", nullptr);
    if (!backend || !exl3_gpu_supported(backend)) return 77;
    printf("GGML_EXL3_INT8=%d\n", g_mode);
    constexpr int K = 2048;              // real hidden size of this model family
    const int widths[] = {2, 4, 5, 6, 7, 8, 10, 12, 14, 16};   // half-bits: K = 1 .. 8, incl. 2.5 / 3.5
    for (int profile : {0, 1}) {
        for (int k2 : widths) for (int m : {1, 8, 13}) run_dense(backend, k2, m, profile, K, 1024, false);
        for (int k2 : widths) for (int t : {1, 8}) run_grouped(backend, k2, t, profile, K, 512);
        for (int t : {1, 7}) run_mixblob(backend, t, profile, K, 512);
        run_dense(backend, 16, 1, profile, K, 16384, true);   // exl3b_8 head shape (output.weight, K = 8)
        run_dense(backend, 16, 8, profile, K, 16384, true);
    }
    ggml_backend_free(backend);
    printf("%s\n", g_ok ? "ALL PASS" : "SOME ROWS ABOVE BOUND");
    return g_ok ? 0 : 1;
}
