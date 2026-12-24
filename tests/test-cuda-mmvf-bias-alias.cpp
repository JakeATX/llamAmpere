// MUL_MAT + ADD fused into one mul_mat_vec launch must not run when the add's output overlaps the matrix-vector input.
// ggml-alloc frees the MUL_MAT's src1 after the MUL_MAT and may give those bytes to the ADD (it cannot go in place when
// an alloc dep holds both of its parents). Unfused, that is correct: the MUL_MAT has finished reading src1. Fused, block r
// writes y[r] while other blocks still read src1, so the result changes from run to run (Mistral 5 Nano decode: the
// latent-up projection + shared-expert add of a pre-attention MoE layer, mean KLD 0.02 between two identical runs).
// Places z = add(mul_mat(W, x), b) over x by hand and checks z against a host reference, several times.
// Exits 77 (skip) without a CUDA device.

#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

int main() {
    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (reg == nullptr || ggml_backend_reg_dev_count(reg) == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    ggml_backend_t backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    if (backend == nullptr) {
        std::printf("CUDA backend init failed: skipped\n");
        return 77;
    }

    const int64_t K = 768;   // Nano latent width
    const int64_t M = 3072;  // Nano hidden width: the output covers x and more

    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, M);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, 1);
    ggml_tensor * y = ggml_mul_mat(ctx, W, x);
    ggml_tensor * z = ggml_add(ctx, y, b);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, z);

    // one buffer, laid out by hand: [x / z] [y] [b] [W]; z starts where x starts
    const size_t align = ggml_backend_get_alignment(backend);
    auto pad = [&](size_t n) { return (n + align - 1) / align * align; };
    const size_t off_xz = 0;
    const size_t off_y  = pad(ggml_nbytes(z));
    const size_t off_b  = off_y + pad(ggml_nbytes(y));
    const size_t off_w  = off_b + pad(ggml_nbytes(b));
    const size_t total  = off_w + pad(ggml_nbytes(W));
    ggml_backend_buffer_t buf = ggml_backend_alloc_buffer(backend, total);
    char * base = (char *) ggml_backend_buffer_get_base(buf);
    ggml_backend_tensor_alloc(buf, x, base + off_xz);
    ggml_backend_tensor_alloc(buf, z, base + off_xz);
    ggml_backend_tensor_alloc(buf, y, base + off_y);
    ggml_backend_tensor_alloc(buf, b, base + off_b);
    ggml_backend_tensor_alloc(buf, W, base + off_w);

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<ggml_bf16_t> w_h(K * M);
    std::vector<float> w_f(K * M), x_h(K), b_h(M);
    for (int64_t i = 0; i < K * M; ++i) {
        w_h[i] = ggml_fp32_to_bf16(dist(rng));
        w_f[i] = ggml_bf16_to_fp32(w_h[i]);
    }
    for (auto & v : x_h) { v = dist(rng); }
    for (auto & v : b_h) { v = dist(rng); }
    std::vector<double> ref(M);
    double ref_rms = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        double acc = b_h[r];
        for (int64_t k = 0; k < K; ++k) {
            acc += (double) w_f[r * K + k] * x_h[k];
        }
        ref[r] = acc;
        ref_rms += acc * acc;
    }
    ref_rms = std::sqrt(ref_rms / M);
    ggml_backend_tensor_set(W, w_h.data(), 0, ggml_nbytes(W));
    ggml_backend_tensor_set(b, b_h.data(), 0, ggml_nbytes(b));

    int failures = 0;
    std::vector<float> z_h(M);
    const int n_trials = 20;
    double worst = 0.0;
    for (int t = 0; t < n_trials; ++t) {
        ggml_backend_tensor_set(x, x_h.data(), 0, ggml_nbytes(x));  // z overwrote x on the previous trial
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            std::printf("FAIL: graph compute\n");
            failures++;
            break;
        }
        ggml_backend_tensor_get(z, z_h.data(), 0, ggml_nbytes(z));
        double max_err = 0.0;
        for (int64_t r = 0; r < M; ++r) {
            max_err = std::fmax(max_err, std::fabs(z_h[r] - ref[r]));
        }
        worst = std::fmax(worst, max_err / ref_rms);
        if (!(max_err <= 1e-3 * ref_rms)) {  // F32 accumulation of K = 768 products: ~1e-6 relative
            std::printf("FAIL trial %d: max |z - ref| = %.6f (ref rms %.4f)\n", t, max_err, ref_rms);
            failures++;
        }
    }
    std::printf("%s: %d trials, worst max|err|/rms %.8f\n", failures ? "FAIL" : "OK", n_trials, worst);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return failures ? 1 : 0;
}
