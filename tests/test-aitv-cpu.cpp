// AIT4V, AIT5V and AIT1.75V to AIT3.5V weights in host memory: MUL_MAT and MUL_MAT_ID on the CPU give the product with the decoded weights.
#include "ggml.h"
#include "ggml-ai4-decode.h"
#include "ggml-aitvl.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <utility>
#include <vector>

static bool run(ggml_backend_t be, ggml_type type, int64_t K, int64_t M, int64_t N, bool ids) {
    const int64_t E = ids ? 3 : 1; // experts
    std::mt19937  rng(uint32_t(type*1000 + K + N));

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor *  w   = ggml_new_tensor_3d(ctx, type, K, M, E);
    ggml_tensor *  x   = ids ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, N) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor *  id  = ids ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, N) : nullptr;
    ggml_tensor *  y   = ids ? ggml_mul_mat_id(ctx, w, x, id) : ggml_mul_mat(ctx, w, x);
    ggml_cgraph *  gf  = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

    std::vector<uint8_t> wd(ggml_nbytes(w));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    if (ggml_is_aitvl(type)) {
        // the reference encoder is slow: 16 encoded rows, repeated
        static std::map<std::pair<int, int64_t>, std::vector<uint8_t>> blocks;
        auto & b = blocks[{ int(type), K }];
        if (b.empty()) {
            std::vector<float> wf(16*K);
            for (auto & v : wf) {
                v = 0.02f*normal(rng);
            }
            b.resize(16*ggml_row_size(type, K));
            ggml_quantize_chunk(type, wf.data(), b.data(), 0, 16, K, nullptr);
        }
        for (size_t o = 0; o < wd.size(); o += b.size()) {
            memcpy(&wd[o], b.data(), b.size());
            // blocks differ by the order of their row scales, where these are the last 16 F16
            if (type == GGML_TYPE_AIT2V || type == GGML_TYPE_AIT3V || type == GGML_TYPE_AIT3V2 || type == GGML_TYPE_AIT175V) {
                uint16_t h[16];
                memcpy(h, &wd[o + b.size() - sizeof(h)], sizeof(h));
                std::rotate(h, h + (o/b.size()) % 16, h + 16);
                memcpy(&wd[o + b.size() - sizeof(h)], h, sizeof(h));
            }
        }
    } else {
        // blocks of 16 rows and 512 columns: 16 scales as F16, then codes; every code is valid
        for (auto & b : wd) {
            b = uint8_t(rng());
        }
        const size_t block = ggml_row_size(type, 512)*16;
        std::uniform_real_distribution<float> scale(0.0004f, 0.0009f);
        for (size_t o = 0; o < wd.size(); o += block) {
            for (int i = 0; i < 16; i++) {
                const ggml_fp16_t h = ggml_fp32_to_fp16(scale(rng));
                memcpy(&wd[o + i*sizeof(h)], &h, sizeof(h));
            }
        }
    }
    std::vector<float> xd(K*N);
    for (auto & v : xd) {
        v = normal(rng);
    }
    std::vector<int32_t> idd(N);
    for (int64_t n = 0; n < N; n++) {
        idd[n] = int32_t(n % E);
    }
    ggml_backend_tensor_set(w, wd.data(), 0, wd.size());
    ggml_backend_tensor_set(x, xd.data(), 0, xd.size()*sizeof(float));
    if (id) {
        ggml_backend_tensor_set(id, idd.data(), 0, idd.size()*sizeof(int32_t));
    }

    bool ok = ggml_backend_supports_op(be, y) && ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
    std::vector<float> yd(M*N);
    if (ok) {
        ggml_backend_tensor_get(y, yd.data(), 0, yd.size()*sizeof(float));
    }
    double err = 0.0;
    double ref = 0.0;
    std::vector<float> slab(16*K);
    for (int64_t n = 0; ok && n < N; n++) {
        const uint8_t * we = wd.data() + idd[n]*(wd.size()/E);
        for (int64_t g = 0; ok && g < M/16; g++) {
            ok = ggml_ai4_dequantize_slab(type, we, K, g, slab.data());
            for (int r = 0; r < 16; r++) {
                double s = 0.0;
                for (int64_t k = 0; k < K; k++) {
                    s += double(slab[r*K + k])*xd[n*K + k];
                }
                const double d = s - yd[n*M + g*16 + r];
                err += d*d;
                ref += s*s;
            }
        }
    }
    ok = ok && std::isfinite(err) && ref > 0.0 && err <= 1e-10*ref;
    printf("%-14s %-10s K %5d M %3d N %2d: error %.3g of %.3g %s\n", ggml_type_name(type), ids ? "MUL_MAT_ID" : "MUL_MAT",
           int(K), int(M), int(N), err, ref, ok ? "ok" : "FAIL");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_backend_t be = ggml_backend_cpu_init();
    int bad = 0;
    for (int threads : { 1, 3 }) {
        ggml_backend_cpu_set_n_threads(be, threads);
        for (ggml_type type : { GGML_TYPE_AIT4V_U2_512, GGML_TYPE_AIT5V_U2_512, GGML_TYPE_AIT175V, GGML_TYPE_AIT2V,
                                GGML_TYPE_AIT25V, GGML_TYPE_AIT3V, GGML_TYPE_AIT35V,
                                GGML_TYPE_AIT3V2, GGML_TYPE_AIT35V2, GGML_TYPE_AIT25V2 }) {
            for (int64_t K : { 256, 512, 1536 }) {
                if (K % 512 != 0 && !ggml_is_aitvl(type)) {
                    continue;
                }
                for (int64_t N : { 1, 7 }) {
                    bad += !run(be, type, K, 48, N, false);
                    bad += !run(be, type, K, 48, N, true);
                }
            }
        }
    }
    ggml_backend_free(be);
    return bad ? 1 : 0;
}
