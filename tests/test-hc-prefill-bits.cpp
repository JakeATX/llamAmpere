// Hyper-connection prompt kernels (ggml-cuda/hc-prefill-fast.cu, hc-prefill-q15.cu) against a double-precision reference
// computed here from the same Q8_0 weights, for the activation rounding chosen by GGML_CUDA_HC_PREFILL_BITS:
//   8 (default) = 8 bits for both products, 15 = 15 bits for both, 1 = 15 bits for the down input only, 2 = for the up input only
// The switch is read once per process: run the test once per value (ctest has one entry each).
//
// The test also emulates each rounding in double precision. That gives two checks per output:
//   - the error of the kernels is the error their rounding must have (a wrong scale, slice, row or column is far off);
//   - where the rounding is 15 bits, the error is at least 20 times smaller than that of 8 bits.
// The fusion counters prove that the kernels under test ran. Exits 77 (skip) without a CUDA device; the kernels need Ampere
// or later, so an older card fails here.

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

static constexpr int64_t HC = 4;

typedef int64_t (*fusion_count_t)(ggml_backend_t, const char *);

struct shape {
    int64_t n_embd;
    int64_t R;
    int64_t T;
    bool    inject;    // merged down + inject weights
    bool    post;      // folded DSV4_HC_POST in front
    bool    one_gamma; // one gamma for all streams
};

// What the two products read: 0 = float, else bits per 32 values
struct rounding {
    int down;
    int up;
};

struct outputs {
    std::vector<double> mixed; // [n_embd, T]
    std::vector<double> inj;   // [HC, T]
};

struct host_data {
    std::vector<float> x;     // norm input [n_embd, HC, T]
    std::vector<float> gamma; // [n_embd, HC]
    std::vector<float> wd;    // [HC*n_embd, R (+ HC)]
    std::vector<float> wu;    // [R, HC*n_embd]
};

static void round_blocks(std::vector<double> & v, int bits) {
    if (bits == 0) {
        return;
    }
    const double top = bits == 8 ? 127.0 : 16256.0;
    for (size_t b = 0; b < v.size(); b += 32) {
        double amax = 0.0;
        for (size_t i = b; i < b + 32; ++i) {
            amax = std::max(amax, std::fabs(v[i]));
        }
        if (amax == 0.0) {
            continue;
        }
        for (size_t i = b; i < b + 32; ++i) {
            v[i] = std::round(v[i] * top / amax) * amax / top;
        }
    }
}

static double dot(const float * w, const double * v, int64_t n) {
    double a[8] = {};
    for (int64_t i = 0; i < n; i += 8) {
        for (int k = 0; k < 8; ++k) {
            a[k] += w[i + k] * v[i + k];
        }
    }
    return a[0] + a[1] + a[2] + a[3] + a[4] + a[5] + a[6] + a[7];
}

static outputs host_mix(const shape & s, const host_data & h, rounding r) {
    const int64_t dim = HC * s.n_embd;
    outputs out;
    out.mixed.resize((size_t) (s.n_embd * s.T));
    out.inj.resize(s.inject ? (size_t) (HC * s.T) : 0);

    const auto run = [&](int64_t t0, int64_t t1) {
        std::vector<double> xn((size_t) dim), xr, lo((size_t) s.R);
        for (int64_t t = t0; t < t1; ++t) {
            for (int64_t c = 0; c < HC; ++c) {
                const float * x = h.x.data() + (t * HC + c) * s.n_embd;
                double sq = 0.0;
                for (int64_t i = 0; i < s.n_embd; ++i) {
                    sq += (double) x[i] * x[i];
                }
                const double sc = 1.0 / std::sqrt(sq / (double) s.n_embd + 1e-6);
                for (int64_t i = 0; i < s.n_embd; ++i) {
                    xn[(size_t) (c * s.n_embd + i)] = sc * x[i] * h.gamma[(size_t) ((s.one_gamma ? 0 : c) * s.n_embd + i)];
                }
            }
            xr = xn;
            round_blocks(xr, r.down);
            for (int64_t k = 0; k < s.R; ++k) {
                const double a = dot(h.wd.data() + k * dim, xr.data(), dim) / (double) HC;
                lo[(size_t) k] = a / (1.0 + std::exp(-a));
            }
            for (int64_t k = 0; s.inject && k < HC; ++k) {
                out.inj[(size_t) (t * HC + k)] = dot(h.wd.data() + (s.R + k) * dim, xr.data(), dim) / (double) HC;
            }
            round_blocks(lo, r.up);
            for (int64_t i = 0; i < s.n_embd; ++i) {
                double sum = 0.0;
                for (int64_t c = 0; c < HC; ++c) {
                    const int64_t row = c * s.n_embd + i;
                    sum += xn[(size_t) row] / (1.0 + std::exp(-dot(h.wu.data() + row * s.R, lo.data(), s.R)));
                }
                out.mixed[(size_t) (t * s.n_embd + i)] = sum / (double) HC;
            }
        }
    };
    const int64_t n_thr = std::min<int64_t>(s.T, std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    std::vector<std::thread> pool;
    for (int64_t i = 0; i < n_thr; ++i) {
        pool.emplace_back(run, s.T * i / n_thr, s.T * (i + 1) / n_thr);
    }
    for (auto & th : pool) {
        th.join();
    }
    return out;
}

struct error {
    double all;   // relative RMS error over all tokens
    double worst; // largest relative RMS error of one token
};

template <typename V>
static error rel_rms(const std::vector<V> & v, const std::vector<double> & ref, int64_t n) {
    double e = 0.0, d = 0.0, worst = 0.0;
    for (size_t t = 0; t < ref.size(); t += (size_t) n) {
        double et = 0.0, dt = 0.0;
        for (size_t i = t; i < t + (size_t) n; ++i) {
            et += ((double) v[i] - ref[i]) * ((double) v[i] - ref[i]);
            dt += ref[i] * ref[i];
        }
        const double w = std::sqrt(et / dt);
        if (!(w <= worst)) { // also takes a NaN, which then stays
            worst = w;
        }
        e += et;
        d += dt;
    }
    return { std::sqrt(e / d), worst };
}

static std::vector<float> set_f32(ggml_tensor * t, const std::vector<float> & v) {
    ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

static std::vector<float> set_q8(ggml_tensor * t, const std::vector<float> & v) {
    std::vector<uint8_t> q(ggml_nbytes(t));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, v.data(), q.data(), 0, t->ne[1], t->ne[0], nullptr);
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
    std::vector<float> f(v.size());
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(q.data(), f.data(), (int64_t) f.size());
    return f;
}

static std::vector<float> get_f32(const ggml_tensor * t) {
    std::vector<float> v((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

static bool run_shape(ggml_backend_t backend, fusion_count_t count, int bits, const shape & s) {
    const int64_t dim = HC * s.n_embd;
    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.n_embd, HC, s.T); // residual with post
    ggml_tensor * blk   = s.post ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.n_embd, s.T) : nullptr;
    ggml_tensor * pw    = s.post ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HC, s.T) : nullptr;
    ggml_tensor * gamma = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.n_embd, s.one_gamma ? 1 : HC);
    ggml_tensor * wd    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, dim, s.R + (s.inject ? HC : 0));
    ggml_tensor * wu    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, s.R, dim);

    // the prompt graph of the model (src/models/qwen4exp.cpp, build_hc_mix)
    ggml_tensor * h  = s.post ? ggml_dsv4_hc_post(ctx, blk, x, pw, nullptr) : x;
    ggml_tensor * xn = ggml_reshape_2d(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, h, 1e-6f), gamma), dim, s.T);
    ggml_tensor * sc = ggml_scale(ctx, ggml_mul_mat(ctx, wd, xn), 1.0f / (float) HC);
    ggml_tensor * lo = s.inject ? ggml_view_2d(ctx, sc, s.R, s.T, sc->nb[1], 0) : sc;
    ggml_tensor * gate  = ggml_mul_mat(ctx, wu, ggml_silu(ctx, lo));
    ggml_tensor * mixed = ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, xn, s.n_embd, HC, s.T),
            ggml_reshape_3d(ctx, gate, s.n_embd, HC, s.T), 1.0f / (float) HC);
    ggml_tensor * inj = s.inject
        ? ggml_cont(ctx, ggml_view_2d(ctx, sc, HC, s.T, sc->nb[1], (size_t) s.R * sizeof(float))) : nullptr;
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, mixed);
    if (inj) {
        ggml_build_forward_expand(gf, inj);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        printf("FAIL: allocation\n");
        ggml_free(ctx);
        return false;
    }

    // Every token has its own scale and data. Some values are outliers, some token columns have much larger ones, and a few
    // large down rows give the up product outliers too.
    std::mt19937 rng((uint32_t) (20270102 + 7919 * s.T + s.n_embd + s.R));
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    host_data d;
    d.x.resize((size_t) ggml_nelements(x));
    for (int64_t t = 0; t < s.T; ++t) {
        for (int64_t c = 0; c < HC; ++c) {
            float * v = d.x.data() + (t * HC + c) * s.n_embd;
            const float scale = (1.0f + 0.25f * (float) (t % 64)) * (1.0f + 0.5f * (float) c);
            for (int64_t i = 0; i < s.n_embd; ++i) {
                v[i] = scale * uni(rng);
            }
            for (int k = 0; k < 8; ++k) {
                v[rng() % (uint64_t) s.n_embd] = scale * (k % 2 ? -1.0f : 1.0f) * (t % 7 == 3 ? 300.0f : 30.0f);
            }
        }
    }
    set_f32(x, d.x);
    if (s.post) {
        std::vector<float> b((size_t) ggml_nelements(blk)), p((size_t) ggml_nelements(pw));
        for (float & v : b) { v = uni(rng); }
        for (float & v : p) { v = 1.0f + uni(rng); }
        set_f32(blk, b);
        set_f32(pw, p);
        for (int64_t t = 0; t < s.T; ++t) {
            for (int64_t c = 0; c < HC; ++c) {
                for (int64_t i = 0; i < s.n_embd; ++i) {
                    d.x[(size_t) ((t * HC + c) * s.n_embd + i)] += b[(size_t) (t * s.n_embd + i)] * p[(size_t) (t * HC + c)];
                }
            }
        }
    }
    std::vector<float> v((size_t) ggml_nelements(gamma));
    for (float & g : v) { g = 1.0f + 0.5f * uni(rng); }
    std::fill(v.begin() + 64, v.begin() + 96, 0.0f); // one block of 32 activations is zero
    d.gamma = set_f32(gamma, v);
    v.resize((size_t) ggml_nelements(wd));
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = (((int64_t) i / dim) % 37 == 5 ? 0.4f : 0.02f) * uni(rng);
    }
    d.wd = set_q8(wd, v);
    v.resize((size_t) ggml_nelements(wu));
    for (float & w : v) { w = 0.5f * uni(rng); }
    d.wu = set_q8(wu, v);

    const int64_t fused0 = count(backend, "hc_prefill_fast");
    const int64_t fine0  = count(backend, "hc_prefill_fine");
    bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    const bool fused = count(backend, "hc_prefill_fast") > fused0;
    const bool fine  = count(backend, "hc_prefill_fine") > fine0;
    const std::vector<float> g_mixed = get_f32(mixed);
    const std::vector<float> g_inj   = inj ? get_f32(inj) : std::vector<float>();

    // once more: the same bits (a captured CUDA graph replays here)
    ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS && ok;
    const bool same = get_f32(mixed) == g_mixed && (!inj || get_f32(inj) == g_inj);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    const rounding r = { bits == 15 || bits == 1 ? 15 : 8, bits == 15 || bits == 2 ? 15 : 8 };
    const outputs ref = host_mix(s, d, { 0, 0 });
    const outputs e8  = host_mix(s, d, { 8, 8 });
    const outputs em  = bits == 8 ? e8 : host_mix(s, d, r);

    printf("n_embd=%d R=%d T=%d inject=%d post=%d one_gamma=%d\n", (int) s.n_embd, (int) s.R, (int) s.T, s.inject, s.post, s.one_gamma);
    const auto check = [&](const char * tag, const std::vector<float> & out, const std::vector<double> & o_ref,
                           const std::vector<double> & o_e8, const std::vector<double> & o_em, int64_t n, bool is_fine) {
        const error got  = rel_rms(out, o_ref, n);
        const error w8   = rel_rms(o_e8, o_ref, n);
        const error want = rel_rms(o_em, o_ref, n);
        // float32 arithmetic adds its own error, visible only next to 15 bits
        const bool match = got.all <= 2.0 * want.all + 2e-6 && got.all >= 0.5 * want.all && got.worst <= 2.5 * want.worst + 5e-6;
        const bool near  = !is_fine || (20.0 * got.all <= w8.all && 20.0 * got.worst <= w8.worst);
        printf("  %-5s relative RMS error %.8f (worst token %.8f), expected %.8f, 8 bits %.8f: %.1f times nearer%s%s\n",
                tag, got.all, got.worst, want.all, w8.all, w8.all / got.all,
                match ? "" : "  FAIL: not the error of this rounding", near ? "" : "  FAIL: less than 20 times nearer than 8 bits");
        ok = ok && match && near;
    };
    check("mixed", g_mixed, ref.mixed, e8.mixed, em.mixed, s.n_embd, bits == 15);
    if (s.inject) {
        check("inj", g_inj, ref.inj, e8.inj, em.inj, HC, r.down == 15);
    }
    if (!fused || fine != (bits != 8)) {
        printf("  FAIL: wrong path (prompt fusion ran: %d, with 15-bit activations: %d)\n", fused, fine);
        ok = false;
    }
    if (!same) {
        printf("  FAIL: the second run differs\n");
        ok = false;
    }
    return ok;
}

int main() {
    const char * env = getenv("GGML_CUDA_HC_PREFILL_BITS");
    const int bits = env != nullptr && env[0] != '\0' ? atoi(env) : 8;
    if (bits != 8 && bits != 15 && bits != 1 && bits != 2) {
        printf("GGML_CUDA_HC_PREFILL_BITS must be 8, 15, 1 or 2\n");
        return 1;
    }
    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (reg == nullptr || ggml_backend_reg_dev_count(reg) == 0) {
        printf("no CUDA device: skipped\n");
        return 77;
    }
    const auto count = (fusion_count_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_fusion_count");
    ggml_backend_t backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    if (backend == nullptr || count == nullptr) {
        printf("CUDA backend init failed: skipped\n");
        return 77;
    }

    std::vector<shape> shapes;
    for (int64_t T : { 16, 17, 64, 155, 512, 2048, 4096 }) {
        shapes.push_back({ 2048, 256, T, true, true, false });
    }
    shapes.push_back({ 2048, 256,  48, true,  false, false });
    shapes.push_back({ 2048, 256,  49, false, true,  false });
    shapes.push_back({ 1024, 128, 155, false, false, true  });
    shapes.push_back({  384, 128,  70, true,  true,  false }); // fewer blocks than warps
    shapes.push_back({ 2560, 384,  97, true,  true,  false });
    shapes.push_back({ 4096, 512,  33, true,  false, true  });

    int failed = 0;
    for (const shape & s : shapes) {
        failed += run_shape(backend, count, bits, s) ? 0 : 1;
    }
    ggml_backend_free(backend);
    printf("%s: GGML_CUDA_HC_PREFILL_BITS=%d, %d of %d shapes failed\n", failed ? "FAIL" : "OK", bits, failed, (int) shapes.size());
    return failed ? 1 : 0;
}
