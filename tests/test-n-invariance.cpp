// MTPINVAR step 1: which ops give different bits for the same token when it is decoded alone (N = 1) and when it
// is one column of a verify batch (N = 2..8)? Probe only: prints one line per diverging (op, type, N) and a summary.
//   test-n-invariance            report; exit 0 (so it can run on any backend)
//   test-n-invariance --strict   exit 1 when anything diverges (the gate MTPINVAR has to turn green)
//   env: NINV_OPS=mul_mat,fa  NINV_TYPES=q8_0,q4_K  NINV_M=2048  NINV_K=5120  NINV_KV=4096
// Each backend that supports the op is probed (CPU first, then the GPU): a CPU row must be N-invariant by construction,
// a GPU row that is not names the kernel route that changes with N (MMVQ vs MMQ, nwarps, FA vec vs tile ...).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static std::string lower_nospace(std::string s) {
    std::string o;
    for (char c : s) if (c != ' ' && c != '\t') o += (char) std::tolower((unsigned char) c);
    return o;
}
// comma list, case-insensitive, spaces ignored; unset/empty = everything
static bool env_has(const char * var, const std::string & item) {
    const char * v = std::getenv(var);
    if (!v || !*v) return true;
    std::string s = "," + lower_nospace(v) + ",";
    return s.find("," + lower_nospace(item) + ",") != std::string::npos;
}
static int env_int(const char * var, int d, int lo, int hi) {
    const char * v = std::getenv(var);
    if (!v || !*v) return d;
    char * end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || x < lo || x > hi) {
        std::fprintf(stderr, "test-n-invariance: %s=%s is not an integer in [%d, %d]\n", var, v, lo, hi);
        std::exit(2);
    }
    return (int) x;
}
static int g_errors = 0; // probes that could not run after the N = 1 reference did (alloc or compute failure): never silent

struct run_result { bool ok = false; std::vector<float> out; };

// MUL_MAT: weights type `t` [K, M], activations f32 [K, N]; returns [M, N]
static run_result run_mul_mat(ggml_backend_t be, ggml_type t, int K, int M, int N, const std::vector<float> & w, const std::vector<float> & act) {
    run_result r;
    ggml_init_params gp = { 16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true };
    ggml_context_ptr ctx { ggml_init(gp) };
    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_tensor * tw = ggml_new_tensor_2d(ctx.get(), t, K, M);
    ggml_tensor * ta = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, K, N);
    ggml_tensor * to = ggml_mul_mat(ctx.get(), tw, ta);
    ggml_set_output(to);
    if (!ggml_backend_supports_op(be, to)) return r;
    ggml_build_forward_expand(gf, to);
    ggml_backend_buffer_ptr bw { ggml_backend_alloc_ctx_tensors(ctx.get(), be) };
    if (!bw) { g_errors++; return r; }
    // quantize on the host, upload
    std::vector<uint8_t> wq(ggml_nbytes(tw));
    if (t == GGML_TYPE_F32) {
        std::memcpy(wq.data(), w.data(), wq.size());
    } else if (t == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(w.data(), (ggml_fp16_t *) wq.data(), (int64_t) K * M);
    } else if (t == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(w.data(), (ggml_bf16_t *) wq.data(), (int64_t) K * M);
    } else {
        ggml_quantize_chunk(t, w.data(), wq.data(), 0, M, K, nullptr);
    }
    ggml_backend_tensor_set(tw, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(ta, act.data(), 0, act.size() * sizeof(float));
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { ggml_backend_synchronize(be); g_errors++; return r; }
    ggml_backend_synchronize(be);
    r.out.resize((size_t) M * N);
    ggml_backend_tensor_get(to, r.out.data(), 0, r.out.size() * sizeof(float));
    r.ok = true;
    return r;
}

// FLASH_ATTN_EXT decode vs verify: q [D, n_q, H, 1], K/V f16 [D, KV, Hkv, 1], mask f16 [KV, pad(n_q), 1, 1] (all visible)
static run_result run_fa(ggml_backend_t be, int D, int H, int Hkv, int KV, int NQ, const std::vector<float> & q, const std::vector<float> & kk, const std::vector<float> & vv) {
    run_result r;
    ggml_init_params gp = { 32 * ggml_tensor_overhead() + ggml_graph_overhead_custom(32, false), nullptr, true };
    ggml_context_ptr ctx { ggml_init(gp) };
    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 32, false);
    ggml_tensor * tq = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, D, NQ, H, 1);
    ggml_tensor * tk = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, D, KV, Hkv, 1);
    ggml_tensor * tv = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, D, KV, Hkv, 1);
    const int padq = (int) GGML_PAD(NQ, 64);
    ggml_tensor * tm = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, KV, padq, 1, 1);
    ggml_tensor * to = ggml_flash_attn_ext(ctx.get(), tq, tk, tv, tm, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
    ggml_set_output(to);
    if (!ggml_backend_supports_op(be, to)) return r;
    ggml_build_forward_expand(gf, to);
    ggml_backend_buffer_ptr bw { ggml_backend_alloc_ctx_tensors(ctx.get(), be) };
    if (!bw) { g_errors++; return r; }
    std::vector<ggml_fp16_t> k16(kk.size()), v16(vv.size()), m16((size_t) KV * padq);
    ggml_fp32_to_fp16_row(kk.data(), k16.data(), (int64_t) kk.size());
    ggml_fp32_to_fp16_row(vv.data(), v16.data(), (int64_t) vv.size());
    for (auto & x : m16) x = ggml_fp32_to_fp16(0.0f);
    ggml_backend_tensor_set(tq, q.data(), 0, q.size() * sizeof(float));
    ggml_backend_tensor_set(tk, k16.data(), 0, k16.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(tv, v16.data(), 0, v16.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(tm, m16.data(), 0, m16.size() * sizeof(ggml_fp16_t));
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { ggml_backend_synchronize(be); g_errors++; return r; }
    ggml_backend_synchronize(be);
    r.out.resize((size_t) ggml_nelements(to));
    ggml_backend_tensor_get(to, r.out.data(), 0, r.out.size() * sizeof(float));
    r.ok = true;
    return r;
}

static bool bits_equal(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

int main(int argc, char ** argv) {
    bool strict = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--strict") == 0) strict = true;
        else { std::fprintf(stderr, "usage: test-n-invariance [--strict]  (env NINV_OPS NINV_TYPES NINV_M NINV_K NINV_KV)\n"); return 2; }
    }
    const int K = env_int("NINV_K", 5120, 256, 65536), M = env_int("NINV_M", 2048, 1, 262144), KV = env_int("NINV_KV", 4096, 64, 1 << 20);
    {
        const char * ops_ok[] = { "mul_mat", "fa" };
        const char * lists[] = { "NINV_OPS", "NINV_TYPES" };
        for (const char * var : lists) {
            const char * v = std::getenv(var);
            if (!v || !*v) continue;
            std::string cur;
            std::string all = lower_nospace(v) + ",";
            for (char c : all) {
                if (c != ',') { cur += c; continue; }
                bool ok = false;
                if (std::strcmp(var, "NINV_OPS") == 0) { for (auto * o : ops_ok) ok |= cur == o; }
                else { for (int t = 0; t < GGML_TYPE_COUNT && !ok; ++t) ok = ggml_type_name((ggml_type) t) && lower_nospace(ggml_type_name((ggml_type) t)) == cur; }
                if (!ok) { std::fprintf(stderr, "test-n-invariance: unknown item '%s' in %s\n", cur.c_str(), var); return 2; }
                cur.clear();
            }
        }
    }
    if (K % 256 != 0) { std::fprintf(stderr, "NINV_K must be a multiple of 256 (k-quant block)\n"); return 2; }
    ggml_backend_load_all();
    std::vector<ggml_backend_t> bes;
    std::vector<std::string> names;
    for (size_t d = 0; d < ggml_backend_dev_count(); ++d) { // every device, not only the first of each type
        ggml_backend_dev_t dev = ggml_backend_dev_get(d);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) continue;
        if (auto * b = ggml_backend_dev_init(dev, nullptr)) { bes.push_back(b); names.push_back(ggml_backend_dev_name(dev)); }
        else { std::printf("INITFAIL device %s did not initialise\n", ggml_backend_dev_name(dev)); g_errors++; }
    }

    std::mt19937 rng(20261218);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> w((size_t) K * M), act((size_t) K * 8);
    for (auto & x : w) x = nd(rng) * 0.05f;
    for (auto & x : act) x = nd(rng);

    const ggml_type types[] = { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL,
                                GGML_TYPE_IQ3_S, GGML_TYPE_Q4_0, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32 };
    int n_diverge = 0, n_probed = 0;
    for (size_t b = 0; b < bes.size(); ++b) {
        if (env_has("NINV_OPS", "mul_mat")) {
            for (ggml_type t : types) {
                const std::string tn = ggml_type_name(t);
                if (!env_has("NINV_TYPES", tn)) continue;
                if (ggml_quantize_requires_imatrix(t)) continue;
                // reference: every column alone (N = 1)
                std::vector<run_result> one(8);
                bool ok = true;
                for (int j = 0; j < 8 && ok; ++j) {
                    std::vector<float> a1(act.begin() + (size_t) j * K, act.begin() + (size_t) (j + 1) * K);
                    one[j] = run_mul_mat(bes[b], t, K, M, 1, w, a1);
                    ok = one[j].ok;
                }
                if (!ok) { std::printf("skip   [%s] mul_mat %s (unsupported)\n", names[b].c_str(), tn.c_str()); g_errors++; continue; }
                for (int N = 2; N <= 8; ++N) {
                    std::vector<float> aN(act.begin(), act.begin() + (size_t) N * K);
                    run_result rN = run_mul_mat(bes[b], t, K, M, N, w, aN);
                    if (!rN.ok) { std::printf("NORUN   [%s] N=%d could not run after N=1 did\n", names[b].c_str(), N); g_errors++; continue; }
                    n_probed++;
                    int cols_bad = 0; long el_bad = 0;
                    for (int j = 0; j < N; ++j) {
                        int bad = 0;
                        for (int m = 0; m < M; ++m) bad += !bits_equal(rN.out[(size_t) j * M + m], one[j].out[m]);
                        cols_bad += bad > 0; el_bad += bad;
                    }
                    if (cols_bad) {
                        n_diverge++;
                        std::printf("DIVERGES [%s] mul_mat %-7s K=%d M=%d N=%d: %d/%d columns differ from N=1 (%ld/%d elements)\n",
                                names[b].c_str(), tn.c_str(), K, M, N, cols_bad, N, el_bad, M * N);
                    }
                }
            }
        }
        if (env_has("NINV_OPS", "fa")) {
            const int D = 128, H = 24, Hkv = 4;
            std::vector<float> kk((size_t) D * KV * Hkv), vv(kk.size()), q((size_t) D * 8 * H);
            for (auto & x : kk) x = nd(rng) * 0.3f;
            for (auto & x : vv) x = nd(rng);
            for (auto & x : q) x = nd(rng);
            // queries laid out [D, n_q, H]: column j of head h sits at (h * n_q + j) * D, so each N needs its own packing
            auto pack = [&](int NQ) {
                std::vector<float> out((size_t) D * NQ * H);
                for (int h = 0; h < H; ++h) for (int j = 0; j < NQ; ++j)
                    std::memcpy(&out[((size_t) h * NQ + j) * D], &q[((size_t) h * 8 + j) * D], D * sizeof(float));
                return out;
            };
            std::vector<run_result> one(8);
            bool ok = true;
            for (int j = 0; j < 8 && ok; ++j) {
                std::vector<float> qj((size_t) D * H);
                for (int h = 0; h < H; ++h) std::memcpy(&qj[(size_t) h * D], &q[((size_t) h * 8 + j) * D], D * sizeof(float));
                one[j] = run_fa(bes[b], D, H, Hkv, KV, 1, qj, kk, vv);
                ok = one[j].ok;
            }
            if (!ok) { std::printf("skip   [%s] flash_attn_ext (unsupported)\n", names[b].c_str()); g_errors++; continue; }
            for (int N = 2; N <= 8; ++N) {
                run_result rN = run_fa(bes[b], D, H, Hkv, KV, N, pack(N), kk, vv);
                if (!rN.ok) { std::printf("NORUN   [%s] N=%d could not run after N=1 did\n", names[b].c_str(), N); g_errors++; continue; }
                n_probed++;
                int cols_bad = 0; long el_bad = 0;
                for (int j = 0; j < N; ++j) {
                    int bad = 0;
                    for (int h = 0; h < H; ++h) for (int d = 0; d < D; ++d) {
                        // FA output is [D, H, n_q]
                        bad += !bits_equal(rN.out[((size_t) j * H + h) * D + d], one[j].out[(size_t) h * D + d]);
                    }
                    cols_bad += bad > 0; el_bad += bad;
                }
                if (cols_bad) {
                    n_diverge++;
                    std::printf("DIVERGES [%s] flash_attn_ext f16 KV=%d N=%d: %d/%d queries differ from N=1 (%ld elements)\n", names[b].c_str(), KV, N, cols_bad, N, el_bad);
                }
            }
        }
    }
    for (auto * b : bes) ggml_backend_free(b);
    std::printf("test-n-invariance: %d probe(s), %d diverge, %d could not run%s\n", n_probed, n_diverge, g_errors, strict ? " (strict)" : " (report only)");
    if (strict && (n_diverge || g_errors || n_probed == 0)) return 1; // a probe that did not run is not a pass
    return 0;
}
