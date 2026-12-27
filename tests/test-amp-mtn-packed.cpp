// Q4_K weights packed 16 rows by 256 values (ggml-cuda/g15-q4u-s4.cuh) times 9 and more rows: against the product in float, and no more than rounding
// away from the way over an unpacked copy. Each way needs a process of its own, since the switches are read once: the test starts itself again with
// GGML_CUDA_AMP_MTN_PACKED=0 and compares the results. Skips without a CUDA device.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

struct q4_k {
    ggml_fp16_t d, dmin;
    uint8_t     scales[12];
    uint8_t     qs[128];
};
static_assert(sizeof(q4_k) == 144, "Q4_K block");

struct weight {
    int64_t            K = 0, m = 0;
    std::vector<q4_k>  b;
    std::vector<float> f;
};

// one 6-bit scale and minimum for all of a block; wild: some blocks 1000 times the others
static weight make(const int64_t K, const int64_t m, const uint32_t seed, const bool wild) {
    std::mt19937 rng(seed);
    weight w;
    w.K = K;
    w.m = m;
    w.b.resize((size_t) (K/256*m));
    w.f.resize((size_t) (K*m));
    for (size_t i = 0; i < w.b.size(); ++i) {
        q4_k & b = w.b[i];
        const uint32_t s = 1 + rng() % 63, n = rng() % 64;
        for (int j = 0; j < 4; ++j) {
            b.scales[j]     = (uint8_t) (s | ((s >> 4) << 6));
            b.scales[j + 4] = (uint8_t) (n | ((n >> 4) << 6));
            b.scales[j + 8] = (uint8_t) ((s & 15) | ((n & 15) << 4));
        }
        // 5 bits, so that the product with s is exact in FP16: only such weights are packed
        const float g = (wild && rng() % 97 == 0 ? 1024.0f : 1.0f)*(float) (16 + rng() % 16)/262144.0f;
        b.d    = ggml_fp32_to_fp16(g);
        b.dmin = ggml_fp32_to_fp16(8.0f*g);
        for (auto & q : b.qs) {
            q = (uint8_t) rng();
        }
        const float d = ggml_fp16_to_fp32(ggml_fp32_to_fp16(ggml_fp16_to_fp32(b.d)*(float) s)), lo = ggml_fp16_to_fp32(b.dmin)*(float) n;
        for (int l = 0; l < 256; ++l) {
            const uint8_t q = b.qs[l/64*32 + l % 32];
            w.f[i*256 + l] = d*(float) (l % 64 < 32 ? q & 15 : q >> 4) - lo;
        }
    }
    return w;
}

static uint64_t fnv(const void * p, const size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ ((const uint8_t *) p)[i])*1099511628211ull;
    }
    return h;
}

struct result {
    uint64_t           hash = 0;
    double             nmse = 0, rms = 0; // against the product in float; root mean square of that product
    std::vector<float> some;              // up to 4096 of the values
};

// kind 0: one product; 1: three products of the same rows, two with a bias; 2: rms_norm, gate, up, GLU, down
static bool run(ggml_backend_t gpu, const int kind, const int64_t K, const int64_t m, const int n, const bool wild, std::map<std::string, result> & results) {
    ggml_init_params ip = { ggml_tensor_overhead()*64 + ggml_graph_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ip), * cg = ggml_init(ip);
    std::vector<weight> w;
    std::vector<ggml_tensor *> tw;
    const auto add = [&](const int64_t k, const int64_t rows) {
        // kind 2: only the last weight is wild. Gate and up both 1000 times the others give activations of some millions, and the
        // 8-bit activation of llama.cpp keeps the sum of 16 of them in 16 bits (mmq.cuh, d2s6): above 65504 it is infinite
        w.push_back(make(k, rows, (uint32_t) (1000*w.size() + K + m + n), wild && !(kind == 2 && w.size() < 2)));
        tw.push_back(ggml_new_tensor_2d(cw, GGML_TYPE_Q4_K, k, rows));
        ggml_format_name(tw.back(), "blk.0.w%d.weight", (int) w.size());
        return tw.back();
    };
    ggml_tensor * x = ggml_new_tensor_2d(cg, GGML_TYPE_F32, K, n);
    ggml_set_input(x);
    std::vector<ggml_tensor *> out, bias;
    if (kind == 0) {
        out = { ggml_mul_mat(cg, add(K, m), x) };
    } else if (kind == 1) {
        for (int i = 0; i < 3; ++i) {
            ggml_tensor * y = ggml_mul_mat(cg, add(K, i ? m/2/16*16 : m), x);
            if (i < 2) {
                bias.push_back(ggml_new_tensor_1d(cw, GGML_TYPE_F32, y->ne[0]));
                y = ggml_add(cg, y, bias.back());
            }
            out.push_back(y);
        }
    } else {
        ggml_tensor * h = ggml_rms_norm(cg, x, 1e-6f);
        ggml_tensor * g = ggml_mul_mat(cg, add(K, m), h), * u = ggml_mul_mat(cg, add(K, m), h);
        out = { ggml_mul_mat(cg, add(m, K), ggml_swiglu_split(cg, g, u)) };
    }
    ggml_cgraph * gf = ggml_new_graph(cg);
    for (auto * t : out) {
        ggml_set_output(t);
        ggml_build_forward_expand(gf, t);
    }
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, gpu);
    ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (size_t i = 0; i < w.size(); ++i) {
        ggml_backend_tensor_set(tw[i], w[i].b.data(), 0, w[i].b.size()*sizeof(q4_k));
    }
    std::mt19937 rng((uint32_t) (K + n));
    std::normal_distribution<float> dist;
    std::vector<std::vector<float>> vb;
    for (auto * b : bias) {
        vb.emplace_back((size_t) b->ne[0]);
        for (auto & v : vb.back()) {
            v = dist(rng);
        }
        ggml_backend_tensor_set(b, vb.back().data(), 0, vb.back().size()*sizeof(float));
    }
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
    ggml_gallocr_alloc_graph(ga, gf);
    std::vector<float> vx((size_t) (K*n));
    for (auto & v : vx) {
        v = dist(rng)*(wild && rng() % 211 == 0 ? 300.0f : 1.0f);
    }
    ggml_backend_tensor_set(x, vx.data(), 0, vx.size()*sizeof(float));
    bool ok = ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS;

    const auto product = [&](const weight & a, const std::vector<float> & v) {
        std::vector<float> y((size_t) (a.m*n));
        for (int c = 0; c < n; ++c) {
            for (int64_t r = 0; r < a.m; ++r) {
                const float * p = &a.f[(size_t) (r*a.K)], * q = &v[(size_t) (c*a.K)];
                float s[16] = {};
                for (int64_t k = 0; k < a.K; k += 16) {
                    for (int l = 0; l < 16; ++l) {
                        s[l] += p[k + l]*q[k + l];
                    }
                }
                double t = 0;
                for (const float l : s) {
                    t += l;
                }
                y[(size_t) (c*a.m + r)] = (float) t;
            }
        }
        return y;
    };
    if (kind == 2) {
        for (int c = 0; c < n; ++c) {
            double s = 0;
            for (int64_t k = 0; k < K; ++k) {
                s += (double) vx[(size_t) (c*K + k)]*vx[(size_t) (c*K + k)];
            }
            for (int64_t k = 0; k < K; ++k) {
                vx[(size_t) (c*K + k)] *= (float) (1.0/std::sqrt(s/(double) K + 1e-6));
            }
        }
        std::vector<float> g = product(w[0], vx), u = product(w[1], vx);
        for (size_t i = 0; i < g.size(); ++i) {
            u[i] *= g[i]/(1.0f + std::exp(-g[i]));
        }
        vx = u;
    }
    for (size_t i = 0; i < out.size(); ++i) {
        const std::vector<float> ref = product(w[kind == 2 ? 2 : i], vx);
        std::vector<float> y(ref.size());
        ggml_backend_tensor_get(out[i], y.data(), 0, y.size()*sizeof(float));
        double e = 0, s = 0;
        for (size_t k = 0; k < y.size(); ++k) {
            const double r = ref[k] + (i < vb.size() ? vb[i][k % vb[i].size()] : 0.0f);
            e += (y[k] - r)*(y[k] - r);
            s += r*r;
        }
        char name[96];
        snprintf(name, sizeof(name), "kind %d K %lld m %lld n %d%s out %d", kind, (long long) K, (long long) m, n, wild ? " wild" : "", (int) i);
        const double limit = kind == 2 ? 2e-3 : 5e-4;
        const bool good = std::isfinite(e) && e <= limit*s;
        result & res = results[name];
        res.hash = fnv(y.data(), y.size()*sizeof(float));
        res.nmse = e/s;
        res.rms  = std::sqrt(s/(double) y.size());
        for (size_t k = 0; k < y.size(); k += 1 + y.size()/4096) {
            res.some.push_back(y[k]);
        }
        if (!std::isfinite(e)) {
            size_t by = 0, br = 0;
            for (size_t k = 0; k < y.size(); ++k) {
                by += !std::isfinite(y[k]);
                br += !std::isfinite(ref[k]);
            }
            printf("%-48s not finite: %zu of %zu on the card, %zu in the reference\n", name, by, y.size(), br);
        }
        if (!good) {
            printf("%-48s NMSE %.8f FAIL\n", name, e/s);
        }
        ok = ok && good;
    }
    ggml_gallocr_free(ga);
    ggml_backend_buffer_free(bw);
    ggml_free(cg);
    ggml_free(cw);
    return ok;
}

int main(int argc, char ** argv) {
    const auto env = [](const char * k, const char * v) {
#ifdef _WIN32
        _putenv_s(k, v);
#else
        setenv(k, v, 1);
#endif
    };
    const bool child = argc > 2 && strcmp(argv[1], "--copy") == 0;
    env("LLAMA_G15_Q4U_S4", "1");
    env("LLAMA_G15_Q4U_S4_COMPACT", "1");
    env("LLAMA_G15_Q4U_S4_PF_STOCK", "1");
    env("LLAMA_G15_Q4U_S4_PF_STOCK_MIN", "33");
    env("GGML_CUDA_AMP_MTN_PACKED", child ? "0" : "33");
    const char * only = getenv("TEST_N");
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !dev; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (strncmp(ggml_backend_dev_name(d), "CUDA", 4) == 0) {
            dev = d;
        }
    }
    if (!dev) {
        printf("no CUDA device: skipped\n");
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
    std::map<std::string, result> h;
    int bad = 0;
    for (const int n : { 33, 43, 48, 49, 64, 65, 93, 128, 129, 200, 300, 512, 768, 769 }) {
        if (only && atoi(only) != n) {
            continue;
        }
        for (const bool wild : { false, true }) {
            bad += !run(gpu, 0, 1280, 1040, n, wild, h);
            bad += !run(gpu, 0, 5376,  256, n, wild, h);
            bad += !run(gpu, 1, 1536, 1168, n, wild, h);
            bad += !run(gpu, 2, 1024, 2560, n, wild, h);
        }
    }
    ggml_backend_free(gpu);
    if (child) {
        FILE * f = fopen(argv[2], "wb");
        if (!f) {
            return 1;
        }
        for (const auto & e : h) {
            const uint32_t n[2] = { (uint32_t) e.first.size(), (uint32_t) e.second.some.size() };
            fwrite(n, sizeof(n), 1, f);
            fwrite(e.first.data(), 1, n[0], f);
            fwrite(&e.second.hash, sizeof(uint64_t), 1, f);
            fwrite(&e.second.nmse, sizeof(double), 1, f);
            fwrite(e.second.some.data(), sizeof(float), n[1], f);
        }
        fclose(f);
        return bad ? 1 : 0;
    }
    const std::string file = std::string("test-amp-mtn-packed.") + std::to_string((unsigned long long) fnv(&h, 8) % 1000000) + ".tmp";
    if (system(("\"" + std::string(argv[0]) + "\" --copy " + file).c_str()) != 0) {
        printf("the way over the copy failed\n");
        ++bad;
    }
    // the sums are formed in another order where the rows or the depth are split at other places: rounding of FP32, and in kind 2 the last bit of the 8-bit activation
    // that the down product reads. So the bar is the error against the exact product, 1 % above that of the way over the copy; products alone also stay near its values
    int same = 0, other = 0, far = 0;
    if (FILE * f = fopen(file.c_str(), "rb")) {
        uint32_t n[2];
        while (fread(n, sizeof(n), 1, f) == 1 && n[0] < 256 && n[1] <= 4096) {
            std::string name(n[0], ' ');
            result c;
            c.some.resize(n[1]);
            if (fread(&name[0], 1, n[0], f) != n[0] || fread(&c.hash, sizeof(uint64_t), 1, f) != 1 || fread(&c.nmse, sizeof(double), 1, f) != 1 ||
                    fread(c.some.data(), sizeof(float), n[1], f) != n[1]) {
                break;
            }
            const result & p = h[name];
            if (p.hash == c.hash) {
                ++same;
                continue;
            }
            ++other;
            double most = p.some.size() == c.some.size() ? 0 : INFINITY;
            for (size_t k = 0; k < c.some.size() && k < p.some.size(); ++k) {
                const double d = std::fabs((double) p.some[k] - c.some[k])/p.rms;
                most = d <= most ? most : d; // also takes a value that is not a number
            }
            // wild: single terms are up to some 100,000 times the others, so what the order of a sum changes is larger against its result (seen: 8e-7, wild 1.2e-5)
            const double rounding = name.find(" wild") == std::string::npos ? 1e-5 : 5e-5;
            const bool good = p.nmse <= 1.01*c.nmse + 1e-9 && most <= (name.compare(0, 6, "kind 2") == 0 ? 0.05 : rounding);
            far += !good;
            printf("%-48s most %.2e of the mean value from the way over the copy, NMSE %.8f against %.8f%s\n", name.c_str(), most, p.nmse, c.nmse, good ? "" : " FAIL");
        }
        fclose(f);
        remove(file.c_str());
    }
    printf("%d outputs, %d cases above the limit, %d with the bits of the way over the copy, %d others, %d of them more than rounding away\n", (int) h.size(), bad, same, other, far);
    return bad || far || same + other != (int) h.size() ? 1 : 0;
}
