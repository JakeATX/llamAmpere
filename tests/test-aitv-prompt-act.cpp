// Prompts with AIT4V_U2_512 / AIT5V_U2_512 weights: the 8-bit activation of a mat-mul made by the launch in front of it
// (ggml-cuda/aitv-prompt-act.cu) against the separate launches, bit for bit:
//   1. GLU -> down
//   2. norm, residual, norm -> gate, up (and up to four products of one activation)
// The rows in between carry a pattern that the joined launch must leave alone, and that the separate launches must overwrite. The separate
// launches run where the rows in between are an output of the graph.

#include "ggml.h"
#include "ggml-ait5v.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static std::vector<uint8_t> random_weights(const ggml_type type, const int64_t K, const int64_t M, std::mt19937 & rng) {
    std::vector<uint8_t> b(ggml_row_size(type, K)*M);
    for (uint8_t & v : b) {
        v = uint8_t(rng());
    }
    const size_t block = type == GGML_TYPE_AIT4V_U2_512 ? AIT4V_BLOCK_BYTES : AIT5V_BLOCK_BYTES;
    std::uniform_real_distribution<float> scale(0.005f, 0.05f);
    for (size_t o = 0; o < b.size(); o += block) {
        for (int i = 0; i < 16; ++i) {
            const ggml_fp16_t h = ggml_fp32_to_fp16(scale(rng));
            memcpy(b.data() + o + 2*i, &h, 2);
        }
    }
    return b;
}

struct result {
    std::vector<std::vector<float>> out;
    std::vector<float>              between;
};

struct graph {
    ggml_context *        ctx;
    ggml_backend_buffer_t buf = nullptr;

    graph() : ctx(ggml_init({ 1024*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true })) {}
    ~graph() {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
};

static std::vector<float> normal(const size_t n, const float sd, std::mt19937 & rng) {
    std::normal_distribution<float> d(0.0f, sd);
    std::vector<float> v(n);
    for (float & x : v) {
        x = d(rng);
    }
    return v;
}

static constexpr float PATTERN = 12345.0f;

// Runs the graph with a pattern in the rows `between`, returns the outputs and what those rows hold afterwards
static result run(ggml_backend_t be, graph & g, ggml_tensor * between, const std::vector<ggml_tensor *> & out) {
    ggml_cgraph * gf = ggml_new_graph(g.ctx);
    for (ggml_tensor * t : out) {
        ggml_build_forward_expand(gf, t);
    }
    result r;
    r.between.assign(ggml_nelements(between), PATTERN);
    ggml_backend_tensor_set(between, r.between.data(), 0, ggml_nbytes(between));
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        return {};
    }
    ggml_backend_tensor_get(between, r.between.data(), 0, ggml_nbytes(between));
    for (ggml_tensor * t : out) {
        r.out.emplace_back(ggml_nelements(t));
        ggml_backend_tensor_get(t, r.out.back().data(), 0, ggml_nbytes(t));
    }
    return r;
}

static bool compare(const char * name, const result & sep, const result & one) {
    if (sep.out.empty() || one.out.empty()) {
        printf("%s: graph failed\n", name);
        return false;
    }
    size_t kept = 0, written = 0, bad = 0, diff = 0, n = 0;
    double sum2 = 0.0;
    for (size_t i = 0; i < sep.between.size(); ++i) {
        kept    += one.between[i] == PATTERN;
        written += sep.between[i] != PATTERN;
    }
    for (size_t k = 0; k < sep.out.size(); ++k) {
        for (size_t i = 0; i < sep.out[k].size(); ++i) {
            bad  += !std::isfinite(sep.out[k][i]) || !std::isfinite(one.out[k][i]);
            diff += memcmp(&sep.out[k][i], &one.out[k][i], sizeof(float)) != 0;
            sum2 += double(sep.out[k][i])*sep.out[k][i];
            ++n;
        }
    }
    const bool joined   = kept == sep.between.size();
    const bool separate = written == sep.between.size();
    const bool ok       = joined && separate && bad == 0 && diff == 0 && sum2 > 0.0;
    printf("%-64s %s: %zu of %zu values differ, %zu not finite, joined launch %s, separate launches %s, rms %.4f\n", name, ok ? "OK" : "FAIL",
        diff, n, bad, joined ? "ran" : "DID NOT RUN", separate ? "ran" : "DID NOT RUN", std::sqrt(sum2/double(n)));
    return ok;
}

static bool test_glu(ggml_backend_t be, const ggml_type type, const ggml_glu_op op, const int64_t K, const int64_t M, const int64_t N) {
    result r[2];
    for (int joined = 0; joined < 2; ++joined) {
        std::mt19937 rng(uint32_t(1000*op + K + N));
        graph g;
        ggml_tensor * w = ggml_new_tensor_2d(g.ctx, type, K, M);
        ggml_tensor * a = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * b = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * x = op == GGML_GLU_OP_SWIGLU_OAI ? ggml_swiglu_oai(g.ctx, a, b, 1.702f, 7.0f) : ggml_glu_split(g.ctx, a, b, op);
        if (op == GGML_GLU_OP_SWIGLU_CLAMP) {
            const float limit = 1.5f;
            memcpy((char *) x->op_params + 3*sizeof(float), &limit, sizeof(float));
        }
        ggml_tensor * y = ggml_mul_mat(g.ctx, w, x);
        if (!joined) {
            ggml_set_output(x);
        }
        g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, be);
        const auto hw = random_weights(type, K, M, rng);
        const auto ha = normal(K*N, 2.0f, rng), hb = normal(K*N, 1.0f, rng);
        ggml_backend_tensor_set(w, hw.data(), 0, hw.size());
        ggml_backend_tensor_set(a, ha.data(), 0, ggml_nbytes(a));
        ggml_backend_tensor_set(b, hb.data(), 0, ggml_nbytes(b));
        r[joined] = run(be, g, x, { y });
    }
    char name[128];
    snprintf(name, sizeof(name), "%s %s K %d M %d rows %d", ggml_type_name(type), ggml_glu_op_name(op), int(K), int(M), int(N));
    return compare(name, r[0], r[1]);
}

static bool test_norm(ggml_backend_t be, const ggml_type type, const int n_mm, const int64_t K, const int64_t M, const int64_t N) {
    result r[2];
    for (int joined = 0; joined < 2; ++joined) {
        std::mt19937 rng(uint32_t(n_mm + K + N));
        graph g;
        ggml_tensor * x     = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * res   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * post  = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, K);
        ggml_tensor * gamma = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, K);
        ggml_tensor * sum   = ggml_add(g.ctx, ggml_mul(g.ctx, ggml_rms_norm(g.ctx, x, 1e-8f), post), res);
        ggml_tensor * h     = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, sum, 1e-5f), gamma);
        std::vector<ggml_tensor *> w, out;
        for (int j = 0; j < n_mm; ++j) {
            w.push_back(ggml_new_tensor_2d(g.ctx, type, K, M*(1 + j%2)));
            out.push_back(ggml_mul_mat(g.ctx, w.back(), h));
        }
        out.push_back(sum);
        ggml_set_output(sum);
        if (!joined) {
            ggml_set_output(h);
        }
        g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, be);
        for (ggml_tensor * t : w) {
            const auto hw = random_weights(type, K, t->ne[1], rng);
            ggml_backend_tensor_set(t, hw.data(), 0, hw.size());
        }
        for (ggml_tensor * t : { x, res, post, gamma }) {
            const auto v = normal(ggml_nelements(t), t == x ? 3.0f : 1.0f, rng);
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        }
        r[joined] = run(be, g, h, out);
    }
    char name[128];
    snprintf(name, sizeof(name), "%s norm, %d products K %d M %d rows %d", ggml_type_name(type), n_mm, int(K), int(M), int(N));
    return compare(name, r[0], r[1]);
}

int main() {
#ifdef _WIN32
    _putenv_s("GGML_CUDA_AITV_PROMPT_ACT", "3");
    _putenv_s("LLAMA_G15_FUSE", "1"); // the norm chain, on by default for the models that have it
#else
    setenv("GGML_CUDA_AITV_PROMPT_ACT", "3", 1);
    setenv("LLAMA_G15_FUSE", "1", 1); // the norm chain, on by default for the models that have it
#endif
    if (ggml_backend_cuda_get_device_count() <= 0) {
        printf("no CUDA device: skipped\n");
        return 77;
    }
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (be == nullptr) {
        return 1;
    }
    int n = 0, n_ok = 0;
    for (const ggml_type type : { GGML_TYPE_AIT5V_U2_512, GGML_TYPE_AIT4V_U2_512 }) {
        for (const int64_t N : { 33, 130, 600, 2048 }) { // up to 32 rows of the 5-bit type go to the kernels for few rows
            n_ok += test_glu(be, type, GGML_GLU_OP_SWIGLU, 2560, 176, N);
            n_ok += test_norm(be, type, 2, 6656, 176, N);
            n += 2;
        }
        for (const ggml_glu_op op : { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP }) {
            n_ok += test_glu(be, type, op, 1536, 64, 77);
            ++n;
        }
        n_ok += test_glu(be, type, GGML_GLU_OP_SWIGLU, 19968, 32, 1024);
        n_ok += test_norm(be, type, 4, 6656, 64, 700);
        n_ok += test_norm(be, type, 1, 4608, 64, 40);
        n_ok += test_norm(be, type, 3, 5120, 64, 40);
        n_ok += test_norm(be, type, 3, 8192, 64, 40);
        n += 5;
    }
    ggml_backend_free(be);
    printf("%d of %d cases passed\n", n_ok, n);
    return n_ok == n ? 0 : 1;
}
