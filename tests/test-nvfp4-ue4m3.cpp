// NVFP4 UE4M3 scale decode on the device, every scale byte: MUL_MAT of an NVFP4 weight whose blocks carry chosen scale bytes
// against F32 activations, CUDA vs CPU, at token counts that take the matvec and the matmul kernels. Prints one HASH line per
// case (FNV-1a of the device output bytes) so two builds can be compared bit for bit. Exits 77 without a GPU device.
// Patterns: all = every byte 0x00..0xFF; sub = only the subnormal bytes 0x01..0x07 and 0x81..0x87 (a flush-to-zero decode gives
// an all-zero output here); spec = 0x00, 0x7F, 0x80, 0xFF mixed with normal bytes.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::vector<float> run(ggml_backend_t be, const std::vector<uint8_t> & w, const std::vector<float> & x, int K, int M, int N) {
    ggml_init_params ip = { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_context * cw = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(cw, GGML_TYPE_NVFP4, K, M);
    ggml_tensor * X = ggml_new_tensor_2d(cw, GGML_TYPE_F32, K, N);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(cw, be);
    ggml_backend_tensor_set(W, w.data(), 0, w.size());
    ggml_backend_tensor_set(X, x.data(), 0, x.size() * sizeof(float));
    ggml_init_params ig = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * cg = ggml_init(ig);
    ggml_tensor * Y = ggml_mul_mat(cg, W, X);
    ggml_cgraph * gf = ggml_new_graph(cg);
    ggml_build_forward_expand(gf, Y);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    std::vector<float> y((size_t) M * N, 0.0f);
    if (ggml_gallocr_alloc_graph(ga, gf) && ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS) {
        ggml_backend_tensor_get(Y, y.data(), 0, y.size() * sizeof(float));
    } else {
        y.clear();
    }
    ggml_gallocr_free(ga);
    ggml_free(cg);
    ggml_backend_buffer_free(buf);
    ggml_free(cw);
    return y;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        printf("no GPU device\n");
        return 77;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!gpu || !cpu) {
        return 77;
    }
    const int K = 512, M = 128;
    const size_t n_blocks = (size_t) M * K / 64;
    static const uint8_t sub_bytes[14]  = { 1, 2, 3, 4, 5, 6, 7, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87 };
    static const uint8_t spec_bytes[8]  = { 0x00, 0x7F, 0x80, 0xFF, 0x40, 0x38, 0x08, 0x47 };
    const char * names[3] = { "all", "sub", "spec" };
    const int ns[] = { 1, 2, 3, 5, 8, 9, 16, 32, 33, 64, 128, 256, 512 };
    int bad = 0;
    for (int pat = 0; pat < 3; ++pat) {
        std::mt19937 rng(1234 + pat);
        std::vector<uint8_t> w(n_blocks * 36);
        for (size_t b = 0; b < n_blocks; ++b) {
            for (int s = 0; s < 4; ++s) {
                const size_t i = b * 4 + s;
                w[b * 36 + s] = pat == 0 ? (uint8_t) ((i * 37 + b / 8) & 0xFF) : pat == 1 ? sub_bytes[(i * 5 + b) % 14] : spec_bytes[(i * 3 + b) % 8];
            }
            for (int q = 0; q < 32; ++q) {
                w[b * 36 + 4 + q] = (uint8_t) (rng() & 0xFF);
            }
        }
        for (int N : ns) {
            std::vector<float> x((size_t) K * N);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (float & v : x) {
                v = nd(rng);
            }
            const std::vector<float> yg = run(gpu, w, x, K, M, N), yc = run(cpu, w, x, K, M, N);
            if (yg.empty() || yc.empty()) {
                printf("FAIL %s N=%d: compute failed\n", names[pat], N);
                ++bad;
                continue;
            }
            double num = 0.0, den = 0.0, ng = 0.0;
            bool finite = true;
            for (size_t i = 0; i < yg.size(); ++i) {
                finite = finite && std::isfinite(yg[i]);
                num += ((double) yg[i] - yc[i]) * ((double) yg[i] - yc[i]);
                den += (double) yc[i] * yc[i];
                ng  += (double) yg[i] * yg[i];
            }
            uint64_t h = 1469598103934665603ull;
            const uint8_t * p = (const uint8_t *) yg.data();
            for (size_t i = 0; i < yg.size() * sizeof(float); ++i) {
                h = (h ^ p[i]) * 1099511628211ull;
            }
            const double rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
            const bool ok = finite && den > 0.0 && ng > 0.0 && rel < 0.03;
            printf("HASH %s N=%d %016llx rel_vs_cpu=%.3e |gpu|=%.4e |cpu|=%.4e %s\n", names[pat], N, (unsigned long long) h, rel, std::sqrt(ng), std::sqrt(den),
                ok ? "OK" : "FAIL");
            bad += !ok;
        }
    }
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    printf("%s\n", bad ? "RESULT FAIL" : "RESULT OK");
    return bad ? 1 : 0;
}
