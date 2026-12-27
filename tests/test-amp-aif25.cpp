// The product of AIF25_V3 weights with 1 to 4 tokens straight from the packed states (GGML_CUDA_AMP_AIF25) must give the bits of the
// kernel for 2 to 8 tokens, which unpacks them: every column of a product with 8 tokens against products with the first 1 to 4 of them.
// Random states and scales; both spans, one and two slabs per block, an odd number of slabs. Skips (exit 0) without a CUDA device
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static std::string g_log;

static void on_log(ggml_log_level, const char * text, void *) {
    g_log += text;
}

static std::vector<float> product(ggml_backend_t backend, ggml_tensor * w, ggml_tensor * x, const int64_t n_tok) {
    ggml_init_params params = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * y = ggml_mul_mat(ctx, w, ggml_view_2d(ctx, x, x->ne[0], n_tok, x->nb[1], 0));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> out(ggml_nelements(y));
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return out;
}

int main() {
#ifdef _WIN32
    _putenv_s("GGML_CUDA_AMP_AIF25", "1");
#else
    setenv("GGML_CUDA_AMP_AIF25", "1", 1);
#endif
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev == nullptr || std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev))) != "CUDA") {
        printf("no CUDA device, skipped\n");
        return 0;
    }
    ggml_log_set(on_log, nullptr);
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);

    int n_bad = 0;
    std::mt19937 rng(7);
    const int64_t shapes[][2] = { { 5120, 5120 }, { 17408, 5120 }, { 5120, 17408 }, { 6656, 6672 }, { 1024, 2576 } }; // columns, rows
    for (const ggml_type type : { GGML_TYPE_AIF25_V3, GGML_TYPE_AIF25_V3_128 }) {
        for (const auto & s : shapes) {
            ggml_init_params params = { ggml_tensor_overhead()*4, nullptr, true };
            ggml_context * ctx = ggml_init(params);
            ggml_tensor * w = ggml_new_tensor_2d(ctx, type, s[0], s[1]);
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s[0], 8);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            std::vector<uint32_t> bits((ggml_nbytes(w) + 3)/4);
            for (uint32_t & b : bits) {
                b = rng() & 0xBFFFBFFFu; // no infinity or NaN among the F16 scales
            }
            ggml_backend_tensor_set(w, bits.data(), 0, ggml_nbytes(w));
            std::normal_distribution<float> normal(0.0f, 1.0f);
            std::vector<float> act(ggml_nelements(x));
            for (float & a : act) {
                a = normal(rng);
            }
            ggml_backend_tensor_set(x, act.data(), 0, ggml_nbytes(x));

            const std::vector<float> all = product(backend, w, x, 8);
            for (int64_t n = 1; n <= 4; ++n) {
                const std::vector<float> few = product(backend, w, x, n);
                size_t diff = 0;
                for (size_t i = 0; i < few.size(); ++i) {
                    diff += memcmp(&few[i], &all[i], sizeof(float)) != 0;
                }
                printf("%s %5d x %5d, %d tokens: %zu of %zu values differ\n", ggml_type_name(type), (int) s[1], (int) s[0], (int) n, diff, few.size());
                n_bad += diff != 0;
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    ggml_backend_free(backend);
    if (g_log.find("[AMP_AIF25]") == std::string::npos) {
        printf("the kernel did not run\n");
        n_bad++;
    }
    printf("%s\n", n_bad == 0 ? "OK" : "FAIL");
    return n_bad == 0 ? 0 : 1;
}
