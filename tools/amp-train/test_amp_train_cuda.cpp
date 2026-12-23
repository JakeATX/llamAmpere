// CUDA verification suite for tools/amp-train (built when GGML_CUDA=ON).
// Covers:
//   1. All 23 AI+ and 14 standard CUDA decoders vs CPU reference.
//   2. Forward and backward CUDA tiled GEMMs across F32/F16/BF16 tiles, M >= N & M < N,
//      tiny workspace stress, and FP16-tile small-gradient non-underflow verification.
//   3. CUDA double-buffered streamer with poison_on_evict=1 and exact 1-copy-per-unit assertion.

#include "amp_train.h"
#include "amp_train_internal.h"

#include "ggml.h"
#include "ggml-ai4.h"
#include "ggml-aif175.h"
#include "ggml-aif25.h"
#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"
#include "ggml-ait.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_failures; \
        return; \
    } \
} while (0)

#define CU_CHECK(expr) do { \
    cudaError_t err_ = (expr); \
    if (err_ != cudaSuccess) { \
        std::fprintf(stderr, "[FAIL] %s:%d: CUDA error %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
        ++g_failures; \
        return; \
    } \
} while (0)

uint16_t make_fp16(std::mt19937 & rng, bool allow_zero) {
    if (allow_zero && (rng() % 7 == 0)) return 0x0000u;
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    float v = dist(rng);
    if (std::fabs(v) < 1e-3f) v = 0.05f;
    return amp_train::f32_to_f16_rn(v);
}

std::vector<uint8_t> make_ai_buf(ggml_type t, int64_t K, int64_t M, uint32_t seed) {
    std::mt19937 rng(seed);
    const uint64_t slice_b = amp_type_slice_nbytes((int32_t) t, K, M);
    std::vector<uint8_t> buf((size_t) slice_b);
    for (uint8_t & b : buf) b = (uint8_t) (rng() & 0xFFu);
    const int64_t n_slabs = M / 16;
    const size_t sb = (size_t) (slice_b / (uint64_t) n_slabs);
    if (ggml_ait_rate(t) != 0) {
        const int k = ggml_ait_rate(t);
        const int64_t S = K / AIT_KS, n_rt = M / AIT_TR;
        const size_t cb = (size_t) AIT_CHUNK_BYTES(k), tb = (size_t) AIT_TRELLIS_BYTES(k);
        for (int64_t rt = 0; rt < n_rt; ++rt) {
            for (int64_t ks = 0; ks < S; ++ks) {
                uint8_t * chk = buf.data() + (size_t) (rt * S + ks) * cb;
                for (int i = 0; i < 16; ++i) {
                    const uint16_t rs = make_fp16(rng, true), cs = make_fp16(rng, false);
                    std::memcpy(chk + tb + 2 * i, &rs, 2);
                    std::memcpy(chk + tb + 32 + 2 * i, &cs, 2);
                }
            }
        }
    } else if (t == GGML_TYPE_AI65NL) {
        for (int64_t g = 0; g < n_slabs; ++g) {
            for (int64_t u = 0; u < K / 128; ++u) {
                uint8_t * unit = buf.data() + (size_t) g * sb + (size_t) u * 1696u;
                const size_t d_off = ((u & 1) == 0) ? 1664u : 0u;
                for (int r = 0; r < 16; ++r) {
                    const uint16_t d = make_fp16(rng, true);
                    std::memcpy(unit + d_off + 2 * r, &d, 2);
                }
            }
        }
    } else if (t == GGML_TYPE_AI8H) {
        for (int64_t g = 0; g < n_slabs; ++g) {
            for (int64_t u = 0; u < K / 128; ++u) {
                uint8_t * unit = buf.data() + (size_t) g * sb + (size_t) u * 2112u;
                for (int r = 0; r < 16; ++r) {
                    const uint32_t ds = (uint32_t) make_fp16(rng, true) | ((rng() & 0xFFFFu) << 16);
                    std::memcpy(unit + 4 * r, &ds, 4);
                }
                for (size_t q = 64; q < 2112; ++q) {
                    if ((int8_t) unit[q] == -128) unit[q] = (uint8_t) -127;
                }
            }
        }
    } else if (t == GGML_TYPE_AIF25_V3 || t == GGML_TYPE_AIF25_V3_128) {
        const int span = (t == GGML_TYPE_AIF25_V3) ? 256 : 128;
        const size_t blk_b = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
        for (int64_t g = 0; g < n_slabs; ++g) {
            for (int64_t sp = 0; sp < K / span; ++sp) {
                uint8_t * blk = buf.data() + (size_t) g * sb + (size_t) sp * blk_b;
                for (int r = 0; r < 16; ++r) {
                    const uint16_t d = make_fp16(rng, true);
                    std::memcpy(blk + 2 * r, &d, 2);
                }
            }
        }
    } else if (t == GGML_TYPE_AIF35_V3 || t == GGML_TYPE_AIF35_V3_128) {
        const int span = (t == GGML_TYPE_AIF35_V3) ? 256 : 128;
        const size_t blk_b = (span == 256) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF35_V3_SPAN128_BYTES;
        for (int64_t g = 0; g < n_slabs; ++g) {
            for (int64_t sp = 0; sp < K / span; ++sp) {
                uint8_t * blk = buf.data() + (size_t) g * sb + (size_t) sp * blk_b;
                for (int r = 0; r < 16; ++r) {
                    const uint16_t d = make_fp16(rng, true);
                    std::memcpy(blk + 2 * r, &d, 2);
                }
            }
        }
    } else if (t == GGML_TYPE_AIF175_U2) {
        for (int64_t g = 0; g < n_slabs; ++g) {
            for (int64_t b = 0; b < K / 512; ++b) {
                uint8_t * blk = buf.data() + (size_t) g * sb + (size_t) b * AIF175_BLOCK_BYTES;
                for (int r = 0; r < 16; ++r) {
                    const uint16_t d = make_fp16(rng, true);
                    std::memcpy(blk + 2 * r, &d, 2);
                }
            }
        }
    } else if (t == GGML_TYPE_AIF25_U || t == GGML_TYPE_AIF25_U2 || t == GGML_TYPE_AIF25_U2_512) {
        const int cps = (t == GGML_TYPE_AIF25_U) ? 1 : (t == GGML_TYPE_AIF25_U2_512) ? 4 : 5;
        const size_t blk_b = (size_t) (32 + cps * 640);
        for (int64_t g = 0; g < n_slabs; ++g) {
            for (int64_t b = 0; b < K / (128 * cps); ++b) {
                uint8_t * blk = buf.data() + (size_t) g * sb + (size_t) b * blk_b;
                for (int r = 0; r < 16; ++r) {
                    const uint16_t d = make_fp16(rng, true);
                    std::memcpy(blk + 2 * r, &d, 2);
                }
            }
        }
    } else if (ggml_ai4v2_rate(t) != 0) {
        const int k = ggml_ai4_rate(t), units = ggml_ai4v2_chunks(t);
        const size_t blk_b = (size_t) AI4V2_BLOCK_BYTES_N(k, units);
        for (int64_t g = 0; g < n_slabs; ++g) {
            for (int64_t b = 0; b < K / ((int64_t) units * AI4U_UK); ++b) {
                uint8_t * blk = buf.data() + (size_t) g * sb + (size_t) b * blk_b;
                for (int r = 0; r < 16; ++r) {
                    const uint16_t d = make_fp16(rng, true);
                    std::memcpy(blk + 2 * r, &d, 2);
                }
            }
        }
    } else {
        const int k = ggml_ai4_rate(t);
        const size_t ub = (size_t) AI4U_UNIT_BYTES(k);
        for (int64_t g = 0; g < n_slabs; ++g) {
            for (int64_t u = 0; u < K / AI4U_UK; ++u) {
                uint8_t * blk = buf.data() + (size_t) g * sb + (size_t) u * ub;
                for (int r = 0; r < 16; ++r) {
                    const uint16_t d = make_fp16(rng, true);
                    std::memcpy(blk + 2 * r, &d, 2);
                }
            }
        }
    }
    return buf;
}

std::vector<uint8_t> make_std_buf(ggml_type t, int64_t K, int64_t M, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> src((size_t) M * (size_t) K);
    for (float & v : src) v = dist(rng);
    const uint64_t nb = amp_type_slice_nbytes((int32_t) t, K, M);
    std::vector<uint8_t> dst((size_t) nb);
    if (t == GGML_TYPE_F32) {
        std::memcpy(dst.data(), src.data(), dst.size());
    } else {
        const size_t w = ggml_quantize_chunk(t, src.data(), dst.data(), 0, M, K, nullptr);
        if (w != dst.size()) {
            const ggml_type_traits * tr = ggml_get_type_traits(t);
            const size_t rb = ggml_row_size(t, K);
            for (int64_t r = 0; r < M; ++r) {
                tr->from_float_ref(src.data() + (size_t) r * (size_t) K, dst.data() + (size_t) r * rb, K);
            }
        }
    }
    return dst;
}

void test_cuda_all_36_decoders() {
    struct Case { ggml_type t; int64_t K; int64_t M; };
    const Case cases[] = {
        { GGML_TYPE_AIT2, 1024, 1024 }, { GGML_TYPE_AIT3, 1024, 1024 },
        { GGML_TYPE_AIT4, 1024, 1024 }, { GGML_TYPE_AIT2P, 1024, 1024 },
        { GGML_TYPE_AIT2_U, 256, 32 },  { GGML_TYPE_AIT3_U, 256, 32 },
        { GGML_TYPE_AIT4_U, 256, 32 },  { GGML_TYPE_AIT5_U, 256, 32 },
        { GGML_TYPE_AIT2P_U, 256, 32 }, { GGML_TYPE_AIT2_U2, 640, 32 },
        { GGML_TYPE_AIT3_U2, 640, 32 }, { GGML_TYPE_AIT4_U2, 640, 32 },
        { GGML_TYPE_AIT2_U2_512, 512, 32 }, { GGML_TYPE_AIT3_U2_512, 512, 32 },
        { GGML_TYPE_AIT4_U2_512, 512, 32 }, { GGML_TYPE_AIF25_U, 256, 32 },
        { GGML_TYPE_AIF25_U2, 640, 32 },    { GGML_TYPE_AIF25_U2_512, 512, 32 },
        { GGML_TYPE_AIF175_U2, 512, 32 },   { GGML_TYPE_AI65NL, 256, 32 },
        { GGML_TYPE_AI8H, 256, 32 },        { GGML_TYPE_AIF25_V3, 256, 32 },
        { GGML_TYPE_AIF25_V3_128, 256, 32 },
        { GGML_TYPE_AIF35_V3, 256, 32 },    { GGML_TYPE_AIF35_V3_128, 256, 32 },
        { GGML_TYPE_F32, 256, 16 },  { GGML_TYPE_F16, 256, 16 },  { GGML_TYPE_BF16, 256, 16 },
        { GGML_TYPE_Q4_0, 256, 16 }, { GGML_TYPE_Q4_1, 256, 16 }, { GGML_TYPE_Q5_0, 256, 16 },
        { GGML_TYPE_Q5_1, 256, 16 }, { GGML_TYPE_Q8_0, 256, 16 }, { GGML_TYPE_Q2_K, 256, 16 },
        { GGML_TYPE_Q3_K, 256, 16 }, { GGML_TYPE_Q4_K, 256, 16 }, { GGML_TYPE_Q5_K, 256, 16 },
        { GGML_TYPE_Q6_K, 256, 16 }, { GGML_TYPE_MXFP4, 256, 16 },
    };

    uint32_t seed = 7000;
    for (const auto & tc : cases) {
        const auto host_buf = amp_type_is_ai_plus((int32_t) tc.t)
            ? make_ai_buf(tc.t, tc.K, tc.M, seed++)
            : make_std_buf(tc.t, tc.K, tc.M, seed++);
        const int64_t r0 = (tc.M >= 1024) ? 32 : 0;
        const int64_t rc = 16;

        std::vector<float> cpu_out((size_t) rc * (size_t) tc.K);
        CHECK(amp_dequant_rows_cpu((int32_t) tc.t, host_buf.data(), host_buf.size(),
                tc.K, tc.M, 0, r0, rc, 1, AMP_DTYPE_F32, cpu_out.data()) == AMP_OK, "cpu dequant failed");

        void * d_in = nullptr;
        float * d_out = nullptr;
        CU_CHECK(cudaMalloc(&d_in, host_buf.size()));
        CU_CHECK(cudaMalloc(&d_out, cpu_out.size() * sizeof(float)));
        CU_CHECK(cudaMemcpy(d_in, host_buf.data(), host_buf.size(), cudaMemcpyHostToDevice));

        CHECK(amp_dequant_rows_cuda((int32_t) tc.t, d_in, host_buf.size(),
                tc.K, tc.M, 0, r0, rc, 1, AMP_DTYPE_F32, d_out, nullptr) == AMP_OK,
              "cuda dequant failed for %s: %s", ggml_type_name(tc.t), amp_last_error());
        CU_CHECK(cudaDeviceSynchronize());

        std::vector<float> gpu_out(cpu_out.size());
        CU_CHECK(cudaMemcpy(gpu_out.data(), d_out, gpu_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(d_in);
        cudaFree(d_out);

        float max_ref = 1.0f;
        for (float v : cpu_out) max_ref = std::max(max_ref, std::fabs(v));
        for (size_t i = 0; i < cpu_out.size(); ++i) {
            const float diff = std::fabs(cpu_out[i] - gpu_out[i]) / max_ref;
            CHECK(diff < 1e-5f, "CUDA vs CPU mismatch for %s at %zu: cpu=%g gpu=%g",
                  ggml_type_name(tc.t), i, cpu_out[i], gpu_out[i]);
        }
    }
    std::printf("[PASS] test_cuda_all_36_decoders (25 AI+ + 14 standard formats)\n");
}

void test_cuda_gemm_small_grad_and_tiny_ws() {
    struct Case {
        ggml_type   t;
        int64_t     K;
        int64_t     M;
        int64_t     N;
        amp_dtype_t io_dt;
        amp_dtype_t tile;
        size_t      ws_b;
        float       dy_scale;
        bool        expect_multi_tile;
    };
    const Case cases[] = {
        { GGML_TYPE_AI65NL, 256, 32, 8,   AMP_DTYPE_F32,  AMP_DTYPE_F32,  4u * 1024u * 1024u, 1.0f,  false },
        { GGML_TYPE_AI65NL, 256, 32, 8,   AMP_DTYPE_F32,  AMP_DTYPE_F16,  4u * 1024u * 1024u, 1e-6f, false }, // Small FP32 dY with FP16 tile
        { GGML_TYPE_AI8H,   256, 16, 24,  AMP_DTYPE_F32,  AMP_DTYPE_BF16, 256u * 1024u,       1.0f,  false }, // M < N (unrotate W)
        { GGML_TYPE_AIT4_U, 256, 64, 12,  AMP_DTYPE_F32,  AMP_DTYPE_BF16, 24u * 1024u,        1.0f,  true  }, // 24 KiB -> forces 2 x 32-row tiles (beta=0 & beta=1!)
        { GGML_TYPE_AIT4_U, 256, 32, 600, AMP_DTYPE_BF16, AMP_DTYPE_BF16, 2u * 1024u * 1024u, 1.0f,  false }, // N=600 > 512 multi-N_chunk + BF16 I/O (need_dx_f32!)
        { GGML_TYPE_AI65NL, 256, 64, 16,  AMP_DTYPE_BF16, AMP_DTYPE_F16,  40u * 1024u,        1.0f,  true  }, // BF16 I/O + F16 tile (40 KiB -> 2 fwd tiles, 4 bwd tiles!)
        { GGML_TYPE_AI65NL, 256, 32, 16,  AMP_DTYPE_F16,  AMP_DTYPE_F16,  2u * 1024u * 1024u, 1.0f,  false }, // FP16 I/O + FP16 tile
        { GGML_TYPE_MXFP4,  256, 32, 12,  AMP_DTYPE_BF16, AMP_DTYPE_BF16, 256u * 1024u,       1.0f,  false }, // MXFP4 default BF16 tile
        { GGML_TYPE_MXFP4,  256, 32, 8,   AMP_DTYPE_F32,  AMP_DTYPE_F32,  256u * 1024u,       1.0f,  false }, // MXFP4 F32 exact fwd/bwd
        { GGML_TYPE_AIF35_V3, 256, 32, 8, AMP_DTYPE_BF16, AMP_DTYPE_BF16, 256u * 1024u,       1.0f,  false }, // AIF35_V3 default BF16 tile
        { GGML_TYPE_AIF35_V3_128, 256, 32, 8, AMP_DTYPE_F32, AMP_DTYPE_F32, 256u * 1024u,     1.0f,  false }, // AIF35_V3_128 H128@K256 F32 exact fwd/bwd
    };
    std::mt19937 rng(8008);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    auto pack_io = [](const std::vector<float> & src, amp_dtype_t dt) -> std::vector<uint8_t> {
        const size_t eb = amp_train::dtype_nbytes(dt);
        std::vector<uint8_t> out(src.size() * eb);
        if (dt == AMP_DTYPE_F32) {
            std::memcpy(out.data(), src.data(), out.size());
        } else if (dt == AMP_DTYPE_F16) {
            uint16_t * p = (uint16_t *) out.data();
            for (size_t i = 0; i < src.size(); ++i) p[i] = amp_train::f32_to_f16_rn(src[i]);
        } else {
            uint16_t * p = (uint16_t *) out.data();
            for (size_t i = 0; i < src.size(); ++i) p[i] = amp_train::f32_to_bf16_rn(src[i]);
        }
        return out;
    };
    auto unpack_io = [](const std::vector<uint8_t> & raw, amp_dtype_t dt, size_t n) -> std::vector<float> {
        std::vector<float> out(n);
        if (dt == AMP_DTYPE_F32) {
            std::memcpy(out.data(), raw.data(), n * sizeof(float));
        } else if (dt == AMP_DTYPE_F16) {
            const uint16_t * p = (const uint16_t *) raw.data();
            for (size_t i = 0; i < n; ++i) out[i] = amp_train::f16_to_f32(p[i]);
        } else {
            const uint16_t * p = (const uint16_t *) raw.data();
            for (size_t i = 0; i < n; ++i) out[i] = amp_train::bf16_to_f32(p[i]);
        }
        return out;
    };

    for (const auto & tc : cases) {
        if (tc.expect_multi_tile) {
            const size_t full_w_bytes = (size_t) tc.M * (size_t) tc.K * amp_train::dtype_nbytes(tc.tile);
            const size_t x_bytes = amp_train::align_up_256((size_t) tc.N * (size_t) tc.K * amp_train::dtype_nbytes(tc.tile));
            CHECK(tc.ws_b < full_w_bytes + x_bytes + 768u, "multi-tile test workspace must be smaller than single tile");
        }
        const auto wbuf = amp_type_is_ai_plus((int32_t) tc.t)
            ? make_ai_buf(tc.t, tc.K, tc.M, (uint32_t) (tc.t + tc.N + (int) tc.io_dt))
            : make_std_buf(tc.t, tc.K, tc.M, (uint32_t) (tc.t + tc.N + (int) tc.io_dt));
        std::vector<float> X((size_t) tc.N * (size_t) tc.K), dY((size_t) tc.N * (size_t) tc.M);
        for (float & v : X)  v = dist(rng);
        for (float & v : dY) v = dist(rng) * tc.dy_scale;

        const auto X_io  = pack_io(X, tc.io_dt);
        const auto dY_io = pack_io(dY, tc.io_dt);
        const auto X_ref_in  = unpack_io(X_io, tc.io_dt, X.size());
        const auto dY_ref_in = unpack_io(dY_io, tc.io_dt, dY.size());

        std::vector<float> Y_cpu(dY.size()), dX_cpu(X.size());
        CHECK(amp_linear_forward_cpu((int32_t) tc.t, wbuf.data(), wbuf.size(), tc.K, tc.M, 0,
                X_ref_in.data(), AMP_DTYPE_F32, tc.N, Y_cpu.data(), AMP_DTYPE_F32, 16) == AMP_OK, "cpu fwd");
        CHECK(amp_linear_backward_dx_cpu((int32_t) tc.t, wbuf.data(), wbuf.size(), tc.K, tc.M, 0,
                dY_ref_in.data(), AMP_DTYPE_F32, tc.N, dX_cpu.data(), AMP_DTYPE_F32, 16) == AMP_OK, "cpu bwd");

        const size_t io_eb = amp_train::dtype_nbytes(tc.io_dt);
        void * d_w = nullptr; void * d_ws = nullptr;
        void * d_x = nullptr; void * d_y = nullptr; void * d_dy = nullptr; void * d_dx = nullptr;
        CU_CHECK(cudaMalloc(&d_w, wbuf.size()));
        CU_CHECK(cudaMalloc(&d_ws, tc.ws_b));
        CU_CHECK(cudaMalloc(&d_x, X.size() * io_eb));
        CU_CHECK(cudaMalloc(&d_y, Y_cpu.size() * io_eb));
        CU_CHECK(cudaMalloc(&d_dy, dY.size() * io_eb));
        CU_CHECK(cudaMalloc(&d_dx, dX_cpu.size() * io_eb));
        CU_CHECK(cudaMemcpy(d_w, wbuf.data(), wbuf.size(), cudaMemcpyHostToDevice));
        CU_CHECK(cudaMemcpy(d_x, X_io.data(), X_io.size(), cudaMemcpyHostToDevice));
        CU_CHECK(cudaMemcpy(d_dy, dY_io.data(), dY_io.size(), cudaMemcpyHostToDevice));

        CHECK(amp_linear_forward_cuda((int32_t) tc.t, d_w, wbuf.size(), tc.K, tc.M, 0,
                d_x, tc.io_dt, tc.N, d_y, tc.io_dt, tc.tile, d_ws, tc.ws_b, nullptr) == AMP_OK,
              "cuda fwd failed: %s", amp_last_error());
        CHECK(amp_linear_backward_dx_cuda((int32_t) tc.t, d_w, wbuf.size(), tc.K, tc.M, 0,
                d_dy, tc.io_dt, tc.N, d_dx, tc.io_dt, tc.tile, d_ws, tc.ws_b, nullptr) == AMP_OK,
              "cuda bwd failed: %s", amp_last_error());
        CU_CHECK(cudaDeviceSynchronize());

        std::vector<uint8_t> Y_raw(Y_cpu.size() * io_eb), dX_raw(dX_cpu.size() * io_eb);
        CU_CHECK(cudaMemcpy(Y_raw.data(), d_y, Y_raw.size(), cudaMemcpyDeviceToHost));
        CU_CHECK(cudaMemcpy(dX_raw.data(), d_dx, dX_raw.size(), cudaMemcpyDeviceToHost));
        cudaFree(d_w); cudaFree(d_ws); cudaFree(d_x); cudaFree(d_y); cudaFree(d_dy); cudaFree(d_dx);

        const auto Y_gpu  = unpack_io(Y_raw, tc.io_dt, Y_cpu.size());
        const auto dX_gpu = unpack_io(dX_raw, tc.io_dt, dX_cpu.size());

        float ys = 1e-12f, dxs = 1e-12f;
        for (float v : Y_cpu)  ys  = std::max(ys,  std::fabs(v));
        for (float v : dX_cpu) dxs = std::max(dxs, std::fabs(v));
        const bool any_bf16 = (tc.io_dt == AMP_DTYPE_BF16 || tc.tile == AMP_DTYPE_BF16);
        const bool any_f16  = (tc.io_dt == AMP_DTYPE_F16  || tc.tile == AMP_DTYPE_F16);
        const float tol_fwd = any_bf16 ? 3e-2f : (any_f16 ? 5e-3f : 1e-4f);
        const float tol_bwd = any_bf16 ? 3e-2f : ((tc.io_dt == AMP_DTYPE_F16) ? 5e-3f : 1e-4f);
        for (size_t i = 0; i < Y_cpu.size(); ++i) {
            CHECK(std::fabs(Y_gpu[i] - Y_cpu[i]) / ys < tol_fwd, "CUDA fwd mismatch");
        }
        for (size_t i = 0; i < dX_cpu.size(); ++i) {
            CHECK(std::fabs(dX_gpu[i] - dX_cpu[i]) / dxs < tol_bwd, "CUDA bwd mismatch");
        }
    }
    std::printf("[PASS] test_cuda_gemm_small_grad_and_tiny_ws (F32/BF16/F16 I/O, M<N, N>512, 24KiB multi-tile beta=1, 1e-6 grad)\n");
}

void test_cuda_poison_streamer() {
    amp_streamer_handle * s = nullptr;
    CHECK(amp_streamer_create(4, 2, 1, 0, 1, &s) == AMP_OK, "cuda streamer create");
    void * slot0 = nullptr; void * slot1 = nullptr;
    CU_CHECK(cudaMalloc(&slot0, 1024));
    CU_CHECK(cudaMalloc(&slot1, 1024));
    CHECK(amp_streamer_register_slot(s, 0, slot0, 1024) == AMP_OK, "reg slot0");
    CHECK(amp_streamer_register_slot(s, 1, slot1, 1024) == AMP_OK, "reg slot1");

    std::vector<void *> host_u(4, nullptr);
    for (int i = 0; i < 4; ++i) {
        CU_CHECK(cudaHostAlloc(&host_u[i], 512, cudaHostAllocPortable));
        std::memset(host_u[i], 0x30 + i, 512);
        CHECK(amp_streamer_register_unit(s, i, 0, nullptr, host_u[i], 512) == AMP_OK, "reg unit");
    }

    // Stream 0..3 with post-acquire prefetch of i+1 -> verify EXACTLY 4 copies total (1 per unit!).
    CHECK(amp_streamer_prefetch_hint(s, 0) == AMP_OK, "prefetch 0");
    for (int i = 0; i < 4; ++i) {
        void * p = nullptr; int32_t sidx = -1; uint64_t gen = 0;
        CHECK(amp_streamer_acquire(s, i, nullptr, &p, &sidx, &gen) == AMP_OK, "acquire %d", i);
        if (i + 1 < 4) CHECK(amp_streamer_prefetch_hint(s, i + 1) == AMP_OK, "prefetch %d", i + 1);
        uint8_t check_b[512];
        CU_CHECK(cudaMemcpy(check_b, p, 512, cudaMemcpyDeviceToHost));
        CHECK(check_b[0] == (uint8_t) (0x30 + i) && check_b[511] == (uint8_t) (0x30 + i), "corrupt unit %d", i);
        CHECK(amp_streamer_release(s, sidx, gen, nullptr) == AMP_OK, "release %d", i);
    }
    uint64_t copies = 0, hits = 0;
    CHECK(amp_streamer_get_stats(s, &copies, &hits) == AMP_OK, "stats");
    CHECK(copies == 4 && hits == 4, "expected 4 copies & 4 prefetch hits, got copies=%llu hits=%llu",
          (unsigned long long) copies, (unsigned long long) hits);

    amp_streamer_destroy(s);
    for (void * p : host_u) cudaFreeHost(p);
    cudaFree(slot0); cudaFree(slot1);
    std::printf("[PASS] test_cuda_poison_streamer (poison_on_evict=1, 4/4 prefetch hits, 1 copy/unit)\n");
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("[SKIP] No CUDA device available; compiled cleanly.\n");
        return 77;
    }
    test_cuda_all_36_decoders();
    test_cuda_gemm_small_grad_and_tiny_ws();
    test_cuda_poison_streamer();
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d CUDA test(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL CUDA UNIT TESTS PASSED!\n");
    return 0;
}
