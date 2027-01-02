#include "q4k-xor8-tc.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(expr)                                                                    \
    do {                                                                                    \
        cudaError_t _e = (expr);                                                            \
        if (_e != cudaSuccess) {                                                            \
            std::fprintf(stderr, "CUDA error at %s:%d: %s (%d)\n",                          \
                         __FILE__, __LINE__, cudaGetErrorString(_e), (int) _e);             \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

static void unpack_q4k_scales_host(const uint8_t * sc, uint32_t out_s[8], uint32_t out_m[8]) {
    for (int j = 0; j < 4; ++j) {
        out_s[j] = sc[j] & 63u;
        out_m[j] = sc[j + 4] & 63u;
    }
    for (int j = 4; j < 8; ++j) {
        out_s[j] = (sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4);
        out_m[j] = (sc[j + 4] >> 4)    | ((sc[j]     >> 6) << 4);
    }
}

static void dequant_q4k_row(const block_q4_K * row_blocks, int n_groups, std::vector<float> & out) {
    out.resize((size_t) n_groups * 256);
    for (int g = 0; g < n_groups; ++g) {
        const block_q4_K & b = row_blocks[g];
        const half2 dm   = *reinterpret_cast<const half2 *>(&b.dm);
        const float d    = __low2float(dm);
        const float dmin = __high2float(dm);
        uint32_t sc[8], mn[8];
        unpack_q4k_scales_host(b.scales, sc, mn);
        for (int k4 = 0; k4 < 4; ++k4) {
            const float a0 = d * (float) sc[2 * k4 + 0];
            const float b0 = dmin * (float) mn[2 * k4 + 0];
            const float a1 = d * (float) sc[2 * k4 + 1];
            const float b1 = dmin * (float) mn[2 * k4 + 1];
            for (int j = 0; j < 32; ++j) {
                const uint8_t byte = b.qs[k4 * 32 + j];
                out[g * 256 + k4 * 64 + j]      = a0 * (float)(byte & 0x0Fu) - b0;
                out[g * 256 + k4 * 64 + 32 + j] = a1 * (float)(byte >> 4)    - b1;
            }
        }
    }
}

static void fill_random_nonuniform_q4k(
        std::vector<uint8_t> & buf, int rows, int cols, uint32_t seed, bool special_d0) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(0.005f, 0.08f);
    std::uniform_int_distribution<int> ub(0, 255);
    const int n_groups = cols / 256;
    buf.resize((size_t) rows * n_groups * sizeof(block_q4_K));
    block_q4_K * blocks = reinterpret_cast<block_q4_K *>(buf.data());
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < n_groups; ++g) {
            block_q4_K & b = blocks[(size_t) r * n_groups + g];
            float dv = ud(rng);
            float mv = ud(rng);
            if (special_d0 && ((r + g) % 5 == 0)) {
                dv = 0.0f;
                mv = 0.125f;
            }
            if (special_d0 && ((r + g) % 7 == 0)) {
                dv = 0.0f;
                mv = 0.0f;
            }
            if (special_d0 && ((r + g) % 11 == 0)) {
                dv = 0.05f;
                mv = 0.0f;
            }
            const half2 dm_h = __floats2half2_rn(dv, mv);
            std::memcpy(&b.dm, &dm_h, sizeof(dm_h));
            // Distinct non-uniform 6-bit scales/mins per k32 sub-block
            for (int i = 0; i < 12; ++i) {
                b.scales[i] = (uint8_t) ub(rng);
            }
            for (int i = 0; i < 128; ++i) {
                b.qs[i] = (uint8_t) ub(rng);
            }
        }
    }
}

static void cpu_ref_quant_gemm(
        const std::vector<float> & W_fp32,
        const std::vector<float> & X,
        int rows, int cols, int M, int x_ld, int y_ld, int act_grp,
        std::vector<float> & Y_ref) {
    Y_ref.assign((size_t) M * y_ld, 0.0f);
    std::vector<float> Xq((size_t) M * cols, 0.0f);
    for (int m = 0; m < M; ++m) {
        if (act_grp == 0) {
            float amax = 0.0f;
            for (int k = 0; k < cols; ++k) {
                const float v = X[(size_t) m * x_ld + k];
                if (std::isfinite(v)) amax = std::fmax(amax, std::fabs(v));
            }
            const float s   = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            for (int k = 0; k < cols; ++k) {
                const float v = X[(size_t) m * x_ld + k];
                int q = std::isfinite(v) && inv > 0.0f ? (int) std::nearbyint(v * inv) : 0;
                q = std::max(-127, std::min(127, q));
                Xq[(size_t) m * cols + k] = (float) q * s;
            }
        } else {
            for (int k0 = 0; k0 < cols; k0 += act_grp) {
                float amax = 0.0f;
                for (int j = 0; j < act_grp; ++j) {
                    const float v = X[(size_t) m * x_ld + k0 + j];
                    if (std::isfinite(v)) amax = std::fmax(amax, std::fabs(v));
                }
                const float s   = amax > 0.0f ? amax / 127.0f : 0.0f;
                const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                for (int j = 0; j < act_grp; ++j) {
                    const float v = X[(size_t) m * x_ld + k0 + j];
                    int q = std::isfinite(v) && inv > 0.0f ? (int) std::nearbyint(v * inv) : 0;
                    q = std::max(-127, std::min(127, q));
                    Xq[(size_t) m * cols + k0 + j] = (float) q * s;
                }
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int k = 0; k < cols; ++k) {
                acc += (double) W_fp32[(size_t) r * cols + k] * (double) Xq[(size_t) m * cols + k];
            }
            Y_ref[(size_t) m * y_ld + r] = (float) acc;
        }
    }
}

static void run_case(int rows, int cols, int M, int act_grp, int mode, int k_q,
                     int x_pad, int y_pad, bool special_d0, uint32_t seed, bool check_det) {
    const int n_groups = cols / 256;
    const int m_pad    = ((M + 7) / 8) * 8;
    const int x_ld     = cols + x_pad;
    const int y_ld     = rows + y_pad;

    std::vector<uint8_t> h_q4k_bytes;
    fill_random_nonuniform_q4k(h_q4k_bytes, rows, cols, seed, special_d0);
    const block_q4_K * h_q4k = reinterpret_cast<const block_q4_K *>(h_q4k_bytes.data());
    const size_t q4k_bytes = h_q4k_bytes.size();

    // Check exact zero-growth byte count
    const size_t wb = q4k_xor8_w_bytes(rows, cols);
    const size_t hb = q4k_xor8_h_bytes(rows, cols);
    if (wb + hb != q4k_bytes) {
        std::fprintf(stderr, "FAIL: non-zero-growth layout %zu + %zu != %zu\n",
                     wb, hb, q4k_bytes);
        std::exit(1);
    }

    std::vector<float> W_fp32((size_t) rows * cols);
    for (int r = 0; r < rows; ++r) {
        std::vector<float> row_f;
        dequant_q4k_row(&h_q4k[(size_t) r * n_groups], n_groups, row_f);
        std::memcpy(&W_fp32[(size_t) r * cols], row_f.data(), (size_t) cols * sizeof(float));
    }

    std::mt19937 rng(seed + 1337u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_X((size_t) M * x_ld, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < cols; ++k) {
            float v = nd(rng);
            // Inject occasional outliers so per-32/G64 vs per-token is stressed.
            if (special_d0 && k == 17) v *= 40.0f;
            h_X[(size_t) m * x_ld + k] = v;
        }
    }

    block_q4_K * d_q4k = nullptr;
    block_q4_K * d_rt  = nullptr;
    void * d_w = nullptr;
    void * d_h = nullptr;
    float * d_x = nullptr;
    float * d_y = nullptr;
    void * d_act = nullptr;

    const size_t act_b = q4k_xor8_act_scratch_bytes(cols, m_pad, act_grp);
    CHECK_CUDA(cudaMalloc(&d_q4k, q4k_bytes));
    CHECK_CUDA(cudaMalloc(&d_rt,  q4k_bytes));
    CHECK_CUDA(cudaMalloc(&d_w, wb));
    CHECK_CUDA(cudaMalloc(&d_h, hb));
    CHECK_CUDA(cudaMalloc(&d_x, h_X.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y, (size_t) M * y_ld * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_act, act_b));

    CHECK_CUDA(cudaMemcpy(d_q4k, h_q4k_bytes.data(), q4k_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x,   h_X.data(),   h_X.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_y, 0xFF, (size_t) M * y_ld * sizeof(float)));

    q4k_xor8_repack_raw(d_q4k, d_w, d_h, rows, cols, 0);
    CHECK_CUDA(cudaGetLastError());

    // Round-trip unpack bit-exact check
    q4k_xor8_unpack_raw(d_w, d_h, d_rt, rows, cols, 0);
    CHECK_CUDA(cudaGetLastError());
    std::vector<uint8_t> h_rt_bytes(q4k_bytes);
    CHECK_CUDA(cudaMemcpy(h_rt_bytes.data(), d_rt, q4k_bytes, cudaMemcpyDeviceToHost));
    if (std::memcmp(h_rt_bytes.data(), h_q4k_bytes.data(), q4k_bytes) != 0) {
        std::fprintf(stderr, "FAIL: unpack round-trip mismatch rows=%d cols=%d\n", rows, cols);
        std::exit(1);
    }

    q4k_xor8_quant_x_raw(d_x, d_act, cols, M, m_pad, x_ld, act_grp, 0);
    CHECK_CUDA(cudaGetLastError());
    bool ok = q4k_xor8_matmul_raw(d_w, d_h, d_act, d_y, rows, cols, M, m_pad, y_ld, act_grp, mode, k_q, 0, 0);
    if (!ok) {
        std::fprintf(stderr, "FAIL: matmul returned false rows=%d cols=%d M=%d grp=%d mode=%d kq=%d\n",
                     rows, cols, M, act_grp, mode, k_q);
        std::exit(1);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_Y((size_t) M * y_ld);
    CHECK_CUDA(cudaMemcpy(h_Y.data(), d_y, h_Y.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Check determinism on repeated runs (especially K-split).
    if (check_det) {
        std::vector<float> h_Y2((size_t) M * y_ld);
        CHECK_CUDA(cudaMemset(d_y, 0x00, (size_t) M * y_ld * sizeof(float)));
        ok = q4k_xor8_matmul_raw(d_w, d_h, d_act, d_y, rows, cols, M, m_pad, y_ld, act_grp, mode, k_q, 0, 0);
        if (!ok) {
            std::fprintf(stderr, "FAIL: repeat matmul failed\n");
            std::exit(1);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_Y2.data(), d_y, h_Y2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < rows; ++r) {
                const size_t idx = (size_t) m * y_ld + r;
                if (std::memcmp(&h_Y[idx], &h_Y2[idx], sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL: nondeterministic output at (m=%d, r=%d) rows=%d cols=%d M=%d grp=%d mode=%d kq=%d\n",
                                 m, r, rows, cols, M, act_grp, mode, k_q);
                    std::exit(1);
                }
            }
        }
    }

    std::vector<float> Y_ref;
    cpu_ref_quant_gemm(W_fp32, h_X, rows, cols, M, x_ld, y_ld, act_grp, Y_ref);

    double max_abs = 0.0, max_rel = 0.0, max_ref = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < rows; ++r) {
            const size_t idx = (size_t) m * y_ld + r;
            const float g = h_Y[idx];
            const float ref = Y_ref[idx];
            if (!std::isfinite(g)) {
                std::fprintf(stderr, "FAIL: non-finite output at (m=%d, r=%d) rows=%d cols=%d M=%d grp=%d mode=%d kq=%d\n",
                             m, r, rows, cols, M, act_grp, mode, k_q);
                std::exit(1);
            }
            const double diff = std::fabs((double) g - (double) ref);
            const double ar = std::fabs((double) ref);
            max_abs = std::fmax(max_abs, diff);
            max_ref = std::fmax(max_ref, ar);
            if (ar > 1e-2) {
                max_rel = std::fmax(max_rel, diff / ar);
            }
        }
    }
    const double norm_err = max_abs / std::fmax(max_ref, 1.0);
    if (norm_err > 1e-4) {
        std::fprintf(stderr, "FAIL: accuracy mismatch rows=%d cols=%d M=%d grp=%d mode=%d kq=%d max_abs=%.6g max_ref=%.6g norm_err=%.6g max_rel=%.6g\n",
                     rows, cols, M, act_grp, mode, k_q, max_abs, max_ref, norm_err, max_rel);
        std::exit(1);
    }

    std::printf("PASS rows=%4d cols=%4d M=%2d grp=%2d mode=%d kq=%d pad=(%d,%d) d0=%d norm_err=%.2e max_abs=%.2e\n",
                rows, cols, M, act_grp, mode, k_q, x_pad, y_pad, (int) special_d0, norm_err, max_abs);

    CHECK_CUDA(cudaFree(d_q4k));
    CHECK_CUDA(cudaFree(d_rt));
    CHECK_CUDA(cudaFree(d_w));
    CHECK_CUDA(cudaFree(d_h));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_y));
    CHECK_CUDA(cudaFree(d_act));
}

static void test_concurrent_streams_and_graph_capture() {
    const int rows = 256, cols = 1024, M = 40;
    const int m_pad = 40;
    const size_t wb = q4k_xor8_w_bytes(rows, cols);
    const size_t hb = q4k_xor8_h_bytes(rows, cols);
    const size_t act_b = q4k_xor8_act_scratch_bytes(cols, m_pad, 0);

    std::vector<uint8_t> h_q4k_bytes;
    fill_random_nonuniform_q4k(h_q4k_bytes, rows, cols, 777u, true);

    std::mt19937 rng(888u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_X0((size_t) M * cols), h_X1((size_t) M * cols);
    for (auto & v : h_X0) v = nd(rng);
    for (auto & v : h_X1) v = nd(rng);

    block_q4_K * d_q4k = nullptr;
    void * d_w = nullptr; void * d_h = nullptr;
    float * d_x0 = nullptr; float * d_x1 = nullptr;
    float * d_y0 = nullptr; float * d_y1 = nullptr;
    float * d_yr = nullptr;
    void * d_a0 = nullptr; void * d_a1 = nullptr;

    CHECK_CUDA(cudaMalloc(&d_q4k, h_q4k_bytes.size()));
    CHECK_CUDA(cudaMalloc(&d_w, wb));
    CHECK_CUDA(cudaMalloc(&d_h, hb));
    CHECK_CUDA(cudaMalloc(&d_x0, h_X0.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x1, h_X1.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y0, (size_t) M * rows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y1, (size_t) M * rows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_yr, (size_t) M * rows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_a0, act_b));
    CHECK_CUDA(cudaMalloc(&d_a1, act_b));

    CHECK_CUDA(cudaMemcpy(d_q4k, h_q4k_bytes.data(), h_q4k_bytes.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x0, h_X0.data(), h_X0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x1, h_X1.data(), h_X1.size() * sizeof(float), cudaMemcpyHostToDevice));
    q4k_xor8_repack_raw(d_q4k, d_w, d_h, rows, cols, 0);
    q4k_xor8_quant_x_raw(d_x0, d_a0, cols, M, m_pad, cols, 0, 0);
    q4k_xor8_quant_x_raw(d_x1, d_a1, cols, M, m_pad, cols, 0, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Reference eager results on standalone slot
    if (!q4k_xor8_init_device(0, 0)) {
        std::fprintf(stderr, "FAIL: q4k_xor8_init_device failed\n");
        std::exit(1);
    }
    if (!q4k_xor8_matmul_raw(d_w, d_h, d_a0, d_y0, rows, cols, M, m_pad, rows, 0, 3, 4, 0, 0, nullptr)) {
        std::fprintf(stderr, "FAIL: ref matmul 0 failed\n");
        std::exit(1);
    }
    if (!q4k_xor8_matmul_raw(d_w, d_h, d_a1, d_y1, rows, cols, M, m_pad, rows, 0, 3, 4, 0, 0, nullptr)) {
        std::fprintf(stderr, "FAIL: ref matmul 1 failed\n");
        std::exit(1);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> ref0((size_t) M * rows), ref1((size_t) M * rows);
    CHECK_CUDA(cudaMemcpy(ref0.data(), d_y0, ref0.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ref1.data(), d_y1, ref1.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Concurrent persistent launches on 2 streams with distinct ws_keys
    cudaStream_t s0, s1;
    CHECK_CUDA(cudaStreamCreate(&s0));
    CHECK_CUDA(cudaStreamCreate(&s1));
    const void * k0 = (const void *) (uintptr_t) 1;
    const void * k1 = (const void *) (uintptr_t) 2;

    // Warm up per-stream slots before concurrent wave
    q4k_xor8_matmul_raw(d_w, d_h, d_a0, d_y0, rows, cols, M, m_pad, rows, 0, 3, 4, 0, s0, k0);
    q4k_xor8_matmul_raw(d_w, d_h, d_a1, d_y1, rows, cols, M, m_pad, rows, 0, 3, 4, 0, s1, k1);
    CHECK_CUDA(cudaStreamSynchronize(s0));
    CHECK_CUDA(cudaStreamSynchronize(s1));

    for (int it = 0; it < 20; ++it) {
        if (!q4k_xor8_matmul_raw(d_w, d_h, d_a0, d_y0, rows, cols, M, m_pad, rows, 0, 3, 4, 0, s0, k0) ||
            !q4k_xor8_matmul_raw(d_w, d_h, d_a1, d_y1, rows, cols, M, m_pad, rows, 0, 3, 4, 0, s1, k1)) {
            std::fprintf(stderr, "FAIL: concurrent persistent launch failed\n");
            std::exit(1);
        }
    }
    CHECK_CUDA(cudaStreamSynchronize(s0));
    CHECK_CUDA(cudaStreamSynchronize(s1));
    std::vector<float> out0(ref0.size()), out1(ref1.size());
    CHECK_CUDA(cudaMemcpy(out0.data(), d_y0, out0.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out1.data(), d_y1, out1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (std::memcmp(out0.data(), ref0.data(), out0.size() * sizeof(float)) != 0 ||
        std::memcmp(out1.data(), ref1.data(), out1.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: concurrent streams corrupted persistent output\n");
        std::exit(1);
    }
    std::printf("PASS concurrent-streams persistent (20x2 overlapping K-split launches)\n");

    // CUDA graph capture & replay on persistent kernel
    CHECK_CUDA(cudaMemsetAsync(d_yr, 0, ref0.size() * sizeof(float), s0));
    CHECK_CUDA(cudaStreamSynchronize(s0));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(s0, cudaStreamCaptureModeGlobal));
    if (!q4k_xor8_matmul_raw(d_w, d_h, d_a0, d_yr, rows, cols, M, m_pad, rows, 0, 3, 4, 0, s0, k0)) {
        std::fprintf(stderr, "FAIL: matmul during graph capture failed\n");
        std::exit(1);
    }
    CHECK_CUDA(cudaStreamEndCapture(s0, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int it = 0; it < 5; ++it) {
        CHECK_CUDA(cudaGraphLaunch(exec, s0));
    }
    CHECK_CUDA(cudaStreamSynchronize(s0));
    std::vector<float> outg(ref0.size());
    CHECK_CUDA(cudaMemcpy(outg.data(), d_yr, outg.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (std::memcmp(outg.data(), ref0.data(), outg.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: CUDA graph replay mismatch\n");
        std::exit(1);
    }
    std::printf("PASS cuda-graph-capture-replay persistent (5x replay bit-exact)\n");

    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaStreamDestroy(s0));
    CHECK_CUDA(cudaStreamDestroy(s1));
    CHECK_CUDA(cudaFree(d_q4k));
    CHECK_CUDA(cudaFree(d_w));
    CHECK_CUDA(cudaFree(d_h));
    CHECK_CUDA(cudaFree(d_x0));
    CHECK_CUDA(cudaFree(d_x1));
    CHECK_CUDA(cudaFree(d_y0));
    CHECK_CUDA(cudaFree(d_y1));
    CHECK_CUDA(cudaFree(d_yr));
    CHECK_CUDA(cudaFree(d_a0));
    CHECK_CUDA(cudaFree(d_a1));
}

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    int dev = 0;
    CHECK_CUDA(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    if (prop.major < 8 || prop.major >= 9) {
        std::printf("SKIP: requires Ampere/Ada sm_80..sm_89 (got sm_%d%d)\n", prop.major, prop.minor);
        return 77;
    }
    std::printf("test-q4k-xor8-tc on %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    // 1. Edge cases: d==0/m!=0, non-uniform scales, outliers, x/y stride padding, odd M tails
    const int ms_small[] = { 2, 3, 7, 8, 9, 15, 16, 17, 31, 32 };
    for (int grp : { 0, 64, 32 }) {
        for (int m : ms_small) {
            run_case(16, 256, m, grp, 1, 0, 0, 0, true, 100u + (uint32_t) m, false);
            run_case(48, 512, m, grp, 2, 0, 13, 7, true, 200u + (uint32_t) m, false);
        }
    }

    // 2. Persistent shapes (M=33..64, TOK=40/48/64, plus wide 16/32) + K-split determinism
    const int ms_persist[] = { 16, 24, 32, 33, 40, 41, 48, 49, 63, 64 };
    for (int grp : { 0, 64, 32 }) {
        for (int m : ms_persist) {
            run_case(256, 1024, m, grp, 3, 0, 0, 0, true, 300u + (uint32_t) m, true);
            if (m >= 33) {
                run_case(128, 1024, m, grp, 3, 4, 5, 11, true, 400u + (uint32_t) m, true);
            }
        }
    }

    // 3. Auto-dispatch across realistic drafter/target shapes (including tail K-split)
    for (int grp : { 0, 64, 32 }) {
        run_case(1024, 2048,  8, grp, 0, 0, 0, 0, false, 501u, true);
        run_case(2048, 4096, 16, grp, 0, 0, 0, 0, false, 502u, true);
        run_case(4096, 4096, 40, grp, 0, 0, 0, 0, false, 503u, true);
        run_case(4096, 4096, 48, grp, 0, 0, 0, 0, false, 504u, true);
        run_case(4096, 4096, 64, grp, 0, 0, 0, 0, false, 505u, true);
        run_case(384,  2048, 40, grp, 0, 3, 0, 0, true,  506u, true);
    }

    // 4. Concurrent multi-stream persistent K-split + CUDA graph capture/replay
    test_concurrent_streams_and_graph_capture();

    q4k_xor8_free_device_ws(dev);
    std::printf("ALL test-q4k-xor8-tc CHECKS PASSED\n");
    return 0;
}
