// Standalone sm_86 CUDA identity, CUDA-graph replay, and microbenchmark harness for
// LLAMA_NANO_MMID_DOWN (large-K MXFP4 routed-expert MUL_MAT_ID).
//
// Build (on any CUDA 12+ host, ~3 s):
//   nvcc -std=c++17 -O3 -arch=sm_86 -use_fast_math -DGGML_USE_CUDA -DGGML_CUDA_USE_GRAPHS \
//     -Iggml/include -Iggml/src -Iggml/src/ggml-cuda \
//     tests/test-mmid-mxfp4-down-cuda.cu -o test-mmid-mxfp4-down-cuda
//
// Run on RTX 3090 (sm_86):
//   ./test-mmid-mxfp4-down-cuda           # runs full 0-ULP identity + CUDA graph replay + perf

#include "mmid-mxfp4-down-kernels.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

static uint64_t g_rng = 0x20261220CAFE1234ULL;

static uint64_t next_u64() {
    g_rng += 0x9e3779b97f4a7c15ULL;
    uint64_t z = g_rng;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float next_f32(float lo = -1.0f, float hi = 1.0f) {
    const double u = (double) (next_u64() >> 11) * (1.0 / (double) (1ULL << 53));
    return (float) (lo + (hi - lo) * u);
}

#define CHECK_CUDA(expr) \
    do { \
        cudaError_t _e = (expr); \
        if (_e != cudaSuccess) { \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__, cudaGetErrorString(_e)); \
            return 1; \
        } \
    } while (0)

// Stock-matching reference Q8_1 quantizer (exact quantize_q8_1_elem<false> math)
__global__ void k_ref_quant_q8_1(
        const float * __restrict__ X, block_q8_1 * __restrict__ q8,
        int nb, int ne11, int64_t x_s1, int64_t x_s2) {
    const int xvec = (int) blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk  = (int) blockIdx.x * 8 + warp;
    if (blk >= nb) {
        return;
    }
    const int rt = xvec / ne11;
    const int rs = xvec % ne11;
    const float * xp = X + (int64_t) rt * x_s2 + (int64_t) rs * x_s1;
    const float xi = xp[(int64_t) blk * 32 + lane];
    float amax = fabsf(xi);
    amax = warp_reduce_max<32>(amax);
    const float  d = amax / 127.0f;
    const int8_t q = (amax == 0.0f) ? (int8_t) 0 : (int8_t) roundf(xi / d);
    block_q8_1 * dst = q8 + (int64_t) xvec * nb + blk;
    dst->qs[lane] = q;
    float sum = warp_reduce_sum<32>((float) q);
    if (lane == 0) {
        dst->ds = make_half2(d, d * sum);
    }
}

// Stock-matching reference mul_mat_vec_q for MXFP4 at n_tok = 1 (QC4_NWARPS_1 = 4, 1 row/CTA, 128 thr/CTA).
__global__ void k_ref_mmvq_t1_mxfp4(
        const uint8_t    * __restrict__ W,
        const block_q8_1 * __restrict__ q8,
        const int32_t    * __restrict__ ids,
        float            * __restrict__ Y,
        int M, int nb, int n_exp, int n_ids, int ne11,
        int64_t w_nb2, int64_t y_s1) {
    const int row         = (int) blockIdx.x;
    const int channel_dst = (int) blockIdx.y;
    const int tid         = (int) threadIdx.y * 32 + (int) threadIdx.x;
    if (row >= M || channel_dst >= n_ids) {
        return;
    }
    const int32_t eid = ids[channel_dst];
    if (eid < 0 || eid >= n_exp) {
        if (tid == 0) {
            Y[(int64_t) channel_dst * y_s1 + row] = 0.0f;
        }
        return;
    }
    const int xvec = (ne11 == 1) ? 0 : channel_dst;
    const block_q8_1 * y = q8 + (int64_t) xvec * nb;
    const uint8_t * exp_w = W + (int64_t) eid * w_nb2;

    float tmp = 0.0f;
    const int iqs = 2 * (tid & 1);
    for (int kbx = tid >> 1; kbx < nb; kbx += 64) {
        tmp += vec_dot_mxfp4_q8_1(exp_w, &y[kbx], row * nb + kbx, iqs);
    }
    __shared__ float s_red[3][32];
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    if (warp > 0) {
        s_red[warp - 1][lane] = tmp;
    }
    __syncthreads();
    if (warp == 0) {
        tmp += s_red[0][lane];
        tmp += s_red[1][lane];
        tmp += s_red[2][lane];
        tmp = warp_reduce_sum<32>(tmp);
        if (lane == 0) {
            Y[(int64_t) channel_dst * y_s1 + row] = tmp;
        }
    }
}

// Stock-matching reference mul_mat_vec_q_moe for MXFP4 at n_tok >= 2 (rows_per_block=2, 1 warp per token/rank)
__global__ void k_ref_mmvq_moe_mxfp4(
        const uint8_t    * __restrict__ W,
        const block_q8_1 * __restrict__ q8,
        const int32_t    * __restrict__ ids,
        float            * __restrict__ Y,
        int M, int nb, int n_exp, int n_ids, int n_tok, int ne11,
        int64_t w_nb2, int64_t y_s1, int64_t y_s2, int ids_stride) {
    constexpr int RPB = 2;
    const int row0        = RPB * (int) blockIdx.x;
    const int channel_dst = (int) blockIdx.y;
    const int token_idx   = (int) threadIdx.y;
    const int lane        = (int) threadIdx.x;
    if (token_idx >= n_tok || row0 >= M) {
        return;
    }
    const int32_t eid = ids[(int64_t) token_idx * ids_stride + channel_dst];
    if (eid < 0 || eid >= n_exp) {
        if (lane < RPB && (row0 + lane) < M) {
            Y[(int64_t) token_idx * y_s2 + (int64_t) channel_dst * y_s1 + row0 + lane] = 0.0f;
        }
        return;
    }
    const int xvec = (ne11 == 1) ? token_idx : (token_idx * n_ids + channel_dst);
    const block_q8_1 * y = q8 + (int64_t) xvec * nb;
    const uint8_t * exp_w = W + (int64_t) eid * w_nb2;

    float tmp[RPB] = {0.0f, 0.0f};
    const int iqs = 2 * (lane & 1);
    for (int kbx = lane >> 1; kbx < nb; kbx += 16) {
#pragma unroll
        for (int i = 0; i < RPB; ++i) {
            if (row0 + i < M) {
                tmp[i] += vec_dot_mxfp4_q8_1(exp_w, &y[kbx], (row0 + i) * nb + kbx, iqs);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RPB; ++i) {
        tmp[i] = warp_reduce_sum<32>(tmp[i]);
    }
    if (lane < RPB && (row0 + lane) < M) {
        Y[(int64_t) token_idx * y_s2 + (int64_t) channel_dst * y_s1 + row0 + lane] = tmp[lane];
    }
}

static void launch_candidate(
        const uint8_t * d_W, const float * d_X, const int32_t * d_ids,
        int8_t * d_qs, half * d_d, float * d_Y,
        int M, int K, int n_exp, int n_ids, int n_tok, int ne11,
        int64_t w_nb2, int64_t x_s1, int64_t x_s2, int64_t y_s1, int64_t y_s2, int ids_stride,
        cudaStream_t stream) {
    const int nb       = K / 32;
    const int n_routes = n_ids * n_tok;
    const int n_xvecs  = (ne11 == 1) ? n_tok : n_routes;
    const dim3 q_grid((unsigned) ((nb + 7) / 8), (unsigned) n_xvecs);
    mmid_mxfp4_down::k_quant_q8_1<<<q_grid, 256, 0, stream>>>(
        d_X, d_ids, d_qs, d_d, nb, n_exp, n_ids, ne11, x_s1, x_s2, ids_stride);

    if (n_tok == 1) {
        const dim3 g1_grid((unsigned) M, (unsigned) n_ids);
        mmid_mxfp4_down::k_gemv_t1<<<g1_grid, 128, 0, stream>>>(
            d_W, d_qs, d_d, d_ids, d_Y, M, nb, n_exp, n_ids, ne11, w_nb2, y_s1);
    } else {
        const dim3 g_grid((unsigned) ((M + 3) / 4), (unsigned) n_routes);
        if (n_tok == 2) {
            mmid_mxfp4_down::k_gemv<2><<<g_grid, 128, 0, stream>>>(
                d_W, d_qs, d_d, d_ids, d_Y, M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, y_s1, y_s2, ids_stride);
        } else if (n_tok == 3) {
            mmid_mxfp4_down::k_gemv<3><<<g_grid, 128, 0, stream>>>(
                d_W, d_qs, d_d, d_ids, d_Y, M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, y_s1, y_s2, ids_stride);
        } else if (n_tok == 4) {
            mmid_mxfp4_down::k_gemv<4><<<g_grid, 128, 0, stream>>>(
                d_W, d_qs, d_d, d_ids, d_Y, M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, y_s1, y_s2, ids_stride);
        } else {
            mmid_mxfp4_down::k_gemv<6><<<g_grid, 128, 0, stream>>>(
                d_W, d_qs, d_d, d_ids, d_Y, M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, y_s1, y_s2, ids_stride);
        }
    }
}

static void launch_reference(
        const uint8_t * d_W, const float * d_X, const int32_t * d_ids,
        block_q8_1 * d_q8, float * d_Y,
        int M, int K, int n_exp, int n_ids, int n_tok, int ne11,
        int64_t w_nb2, int64_t x_s1, int64_t x_s2, int64_t y_s1, int64_t y_s2, int ids_stride,
        cudaStream_t stream) {
    const int nb      = K / 32;
    const int n_xvecs = (ne11 == 1) ? n_tok : (n_ids * n_tok);
    const dim3 q_grid((unsigned) ((nb + 7) / 8), (unsigned) n_xvecs);
    k_ref_quant_q8_1<<<q_grid, 256, 0, stream>>>(d_X, d_q8, nb, ne11, x_s1, x_s2);
    if (n_tok == 1) {
        // Matches stock mul_mat_vec_q<MXFP4, 1> (QC4_NWARPS_1 = 4, 128 thr/CTA, 1 row/CTA).
        const dim3 r_grid((unsigned) M, (unsigned) n_ids);
        const dim3 r_blk(32, 4);
        k_ref_mmvq_t1_mxfp4<<<r_grid, r_blk, 0, stream>>>(
            d_W, d_q8, d_ids, d_Y, M, nb, n_exp, n_ids, ne11, w_nb2, y_s1);
    } else {
        // Matches stock mul_mat_vec_q_moe<MXFP4, 2> (n_tok = 2..7; note stock n_tok=8 uses MMQ).
        const dim3 r_grid((unsigned) ((M + 1) / 2), (unsigned) n_ids);
        const dim3 r_blk(32, (unsigned) n_tok);
        k_ref_mmvq_moe_mxfp4<<<r_grid, r_blk, 0, stream>>>(
            d_W, d_q8, d_ids, d_Y, M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, y_s1, y_s2, ids_stride);
    }
}

static int verify_case(
        const char * name, int M, int K, int n_exp, int n_ids, int n_tok, int ne11,
        int ids_stride, const std::vector<int32_t> & h_ids, bool test_graph) {
    const int nb = K / 32;
    const size_t row_bytes = (size_t) nb * 17u;
    const size_t w_nb2     = (row_bytes * (size_t) M + 15u) & ~size_t(15u);
    const size_t w_bytes   = w_nb2 * (size_t) n_exp;
    const int n_xvecs      = (ne11 == 1) ? n_tok : (n_ids * n_tok);
    const size_t x_elems   = (size_t) n_xvecs * (size_t) K;
    const size_t y_elems   = (size_t) n_tok * (size_t) n_ids * (size_t) M;

    std::vector<uint8_t> h_W(w_bytes);
    for (size_t i = 0; i < w_bytes; ++i) {
        h_W[i] = (uint8_t) (next_u64() & 0xFFu);
    }
    for (int e = 0; e < n_exp; ++e) {
        for (int r = 0; r < M; ++r) {
            for (int b = 0; b < nb; ++b) {
                h_W[(size_t) e * w_nb2 + (size_t) r * row_bytes + (size_t) b * 17] =
                    (b == 0 && r % 11 == 0) ? (uint8_t) 0 : (uint8_t) (121 + (next_u64() % 11u));
            }
        }
    }
    std::vector<float> h_X(x_elems);
    for (size_t i = 0; i < x_elems; ++i) {
        h_X[i] = next_f32(-2.0f, 2.0f);
    }
    if (x_elems >= 64) {
        std::fill(h_X.begin() + 32, h_X.begin() + 64, 0.0f); // amax == 0 block
    }

    uint8_t    * d_W = nullptr;
    float      * d_X = nullptr;
    int32_t    * d_ids = nullptr;
    float      * d_Y_ref = nullptr;
    float      * d_Y_got = nullptr;
    block_q8_1 * d_q8_ref = nullptr;
    char       * d_scratch = nullptr;

    const size_t d_off         = mmid_mxfp4_down_q8_d_offset(n_xvecs, nb);
    const size_t scratch_bytes = mmid_mxfp4_down_scratch_bytes(n_xvecs, nb);

    CHECK_CUDA(cudaMalloc(&d_W, w_bytes));
    CHECK_CUDA(cudaMalloc(&d_X, x_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_Y_ref, y_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Y_got, y_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q8_ref, (size_t) n_xvecs * nb * sizeof(block_q8_1)));
    CHECK_CUDA(cudaMalloc(&d_scratch, scratch_bytes));

    CHECK_CUDA(cudaMemcpy(d_W, h_W.data(), w_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), x_elems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    // Fill Y with non-zero sentinel so skipped routes must explicitly write 0.0f
    CHECK_CUDA(cudaMemset(d_Y_ref, 0x3F, y_elems * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_Y_got, 0x3F, y_elems * sizeof(float)));

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    const int64_t x_s1 = K;
    const int64_t x_s2 = (int64_t) ne11 * K;
    const int64_t y_s1 = M;
    const int64_t y_s2 = (int64_t) n_ids * M;

    launch_reference(d_W, d_X, d_ids, d_q8_ref, d_Y_ref, M, K, n_exp, n_ids, n_tok, ne11,
                     (int64_t) w_nb2, x_s1, x_s2, y_s1, y_s2, ids_stride, stream);
    CHECK_CUDA(cudaGetLastError());

    int8_t * d_qs = reinterpret_cast<int8_t *>(d_scratch);
    half   * d_d  = reinterpret_cast<half *>(d_scratch + d_off);

    if (test_graph) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_candidate(d_W, d_X, d_ids, d_qs, d_d, d_Y_got, M, K, n_exp, n_ids, n_tok, ne11,
                         (int64_t) w_nb2, x_s1, x_s2, y_s1, y_s2, ids_stride, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
    } else {
        launch_candidate(d_W, d_X, d_ids, d_qs, d_d, d_Y_got, M, K, n_exp, n_ids, n_tok, ne11,
                         (int64_t) w_nb2, x_s1, x_s2, y_s1, y_s2, ids_stride, stream);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }

    std::vector<float> h_ref(y_elems), h_got(y_elems);
    CHECK_CUDA(cudaMemcpy(h_ref.data(), d_Y_ref, y_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_got.data(), d_Y_got, y_elems * sizeof(float), cudaMemcpyDeviceToHost));

    size_t mismatches = 0;
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    for (size_t i = 0; i < y_elems; ++i) {
        uint32_t u0 = 0, u1 = 0;
        std::memcpy(&u0, &h_ref[i], 4);
        std::memcpy(&u1, &h_got[i], 4);
        if (u0 != u1) {
            ++mismatches;
            const float diff = std::fabs(h_ref[i] - h_got[i]);
            max_abs = std::max(max_abs, diff);
            const float denom = std::max(1.0f, std::fabs(h_ref[i]));
            max_rel = std::max(max_rel, diff / denom);
        }
    }

    cudaStreamDestroy(stream);
    cudaFree(d_W); cudaFree(d_X); cudaFree(d_ids);
    cudaFree(d_Y_ref); cudaFree(d_Y_got); cudaFree(d_q8_ref); cudaFree(d_scratch);

    // Both n_tok == 1 (4-warp coop-K) and n_tok >= 2 (1-warp/row) are 0-ULP bit-exact vs stock mmvq / mmvq_moe!
    if (mismatches != 0) {
        fprintf(stderr, "FAIL %-32s mismatches=%zu/%zu max_abs=%.9g max_rel=%.9g\n",
                name, mismatches, y_elems, max_abs, max_rel);
        return 1;
    }
    printf("PASS %-32s 0-ULP exact (%zu floats%s)\n", name, y_elems, test_graph ? ", graph" : "");
    return 0;
}

// 32 MB L2 flush kernel so every timed iteration reads cold weights from GDDR6X HBM (no 6 MB L2 bias).
__global__ void k_flush_l2(uint4 * buf, size_t n_u4, uint32_t salt) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        buf[i] = make_uint4(salt, salt ^ 1u, salt ^ 2u, salt ^ 3u);
    }
}

static int bench_suite() {
    const int M = 768, K = 4096, n_exp = 512, n_ids = 10, nb = K / 32;
    const size_t row_bytes = (size_t) nb * 17u;
    const size_t w_nb2     = row_bytes * (size_t) M; // 1,671,168 B (16B-aligned)
    const size_t w_bytes   = w_nb2 * (size_t) n_exp; // 855.6 MB
    const size_t flush_bytes = 32u * 1024u * 1024u;
    const size_t flush_u4    = flush_bytes / sizeof(uint4);

    uint8_t * d_W = nullptr;
    float   * d_X = nullptr;
    int32_t * d_ids = nullptr;
    float   * d_Y = nullptr;
    block_q8_1 * d_q8_ref = nullptr;
    char    * d_scratch = nullptr;
    uint4   * d_flush = nullptr;

    const int max_routes = n_ids * 8;
    const size_t d_off         = mmid_mxfp4_down_q8_d_offset(max_routes, nb);
    const size_t scratch_bytes = mmid_mxfp4_down_scratch_bytes(max_routes, nb);

    CHECK_CUDA(cudaMalloc(&d_W, w_bytes));
    CHECK_CUDA(cudaMalloc(&d_X, (size_t) max_routes * K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids, (size_t) max_routes * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_Y, (size_t) max_routes * M * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q8_ref, (size_t) max_routes * nb * sizeof(block_q8_1)));
    CHECK_CUDA(cudaMalloc(&d_scratch, scratch_bytes));
    CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));
    CHECK_CUDA(cudaMemset(d_W, 0x55, w_bytes));
    CHECK_CUDA(cudaMemset(d_X, 0x3C, (size_t) max_routes * K * sizeof(float)));

    cudaStream_t stream = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    int8_t * d_qs = reinterpret_cast<int8_t *>(d_scratch);
    half   * d_d  = reinterpret_cast<half *>(d_scratch + d_off);

    printf("\n=== Cold-L2 RTX 3090 MXFP4 ffn_moe_down Perf (M=768, K=4096, n_exp=512, n_ids=10; 32 MB L2 flush/iter) ===\n");
    printf("Note: nt=1 ref is 4-warp stock mmvq; nt=2..7 ref is stock mmvq_moe; nt=8 stock uses MMQ (use test-backend-ops for nt=8).\n");
    printf("%-14s %2s %4s %4s | %8s | %9s %9s %8s | %9s %9s | %10s\n",
           "regime", "nt", "act", "uniq", "936G_min", "ref_us", "new_us", "delta", "ref_GB/s", "new_GB/s", "28L_save");

    for (int regime = 0; regime < 2; ++regime) {
        const char * rname = (regime == 0) ? "uniform_512" : "nano_hot_split";
        for (int nt : {1, 2, 3, 4, 6, 8}) {
            const int n_routes = n_ids * nt;
            std::vector<int32_t> h_ids((size_t) n_routes);
            std::vector<bool> seen((size_t) n_exp, false);
            int active = 0, uniq = 0;
            for (int t = 0; t < nt; ++t) {
                std::vector<bool> used_tok((size_t) n_exp, false);
                for (int s = 0; s < n_ids; ++s) {
                    int32_t eid = -1;
                    if (regime == 0) {
                        do { eid = (int32_t) (next_u64() % (uint64_t) n_exp); } while (used_tok[eid]);
                    } else {
                        // ~75% hot MXFP4 routes skewed across top-36 experts (~20-35% dupes), ~25% cold (-1 skipped)
                        if ((next_u64() % 4u) == 0u) {
                            eid = -1;
                        } else {
                            do { eid = (int32_t) (next_u64() % 36u); } while (used_tok[eid]);
                        }
                    }
                    h_ids[(size_t) t * n_ids + s] = eid;
                    if (eid >= 0) {
                        used_tok[eid] = true;
                        ++active;
                        if (!seen[eid]) {
                            seen[eid] = true;
                            ++uniq;
                        }
                    }
                }
            }
            CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), (size_t) n_routes * sizeof(int32_t), cudaMemcpyHostToDevice));

            const int warmup = 10, iters = 60;
            const int64_t x_s1 = K, x_s2 = (int64_t) n_ids * K, y_s1 = M, y_s2 = (int64_t) n_ids * M;

            auto time_cold_l2 = [&](bool use_new) -> double {
                for (int i = 0; i < warmup; ++i) {
                    k_flush_l2<<<(unsigned) ((flush_u4 + 255u) / 256u), 256, 0, stream>>>(d_flush, flush_u4, (uint32_t) i);
                    if (use_new) {
                        launch_candidate(d_W, d_X, d_ids, d_qs, d_d, d_Y, M, K, n_exp, n_ids, nt, n_ids,
                                         (int64_t) w_nb2, x_s1, x_s2, y_s1, y_s2, n_ids, stream);
                    } else {
                        launch_reference(d_W, d_X, d_ids, d_q8_ref, d_Y, M, K, n_exp, n_ids, nt, n_ids,
                                         (int64_t) w_nb2, x_s1, x_s2, y_s1, y_s2, n_ids, stream);
                    }
                }
                std::vector<double> samples;
                samples.reserve((size_t) iters);
                for (int i = 0; i < iters; ++i) {
                    k_flush_l2<<<(unsigned) ((flush_u4 + 255u) / 256u), 256, 0, stream>>>(d_flush, flush_u4, (uint32_t) (i + 100));
                    cudaEventRecord(ev0, stream);
                    if (use_new) {
                        launch_candidate(d_W, d_X, d_ids, d_qs, d_d, d_Y, M, K, n_exp, n_ids, nt, n_ids,
                                         (int64_t) w_nb2, x_s1, x_s2, y_s1, y_s2, n_ids, stream);
                    } else {
                        launch_reference(d_W, d_X, d_ids, d_q8_ref, d_Y, M, K, n_exp, n_ids, nt, n_ids,
                                         (int64_t) w_nb2, x_s1, x_s2, y_s1, y_s2, n_ids, stream);
                    }
                    cudaEventRecord(ev1, stream);
                    cudaEventSynchronize(ev1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev0, ev1);
                    samples.push_back((double) ms * 1000.0);
                }
                std::sort(samples.begin(), samples.end());
                return samples[samples.size() / 2];
            };

            const double ref_us = time_cold_l2(false);
            const double new_us = time_cold_l2(true);

            const double raw_mb  = (double) active * (double) w_nb2 / 1e6;
            const double uniq_mb = (double) uniq   * (double) w_nb2 / 1e6;
            const double min_us  = uniq_mb / 0.936; // theoretical 936 GB/s floor on uniq weights
            const double ref_bw  = raw_mb  / (ref_us * 1e-3);
            const double new_bw  = uniq_mb / (new_us * 1e-3);
            const double delta   = (new_us - ref_us) / ref_us * 100.0;
            const double save_ms = (ref_us - new_us) * 28.0 / 1000.0;
            printf("%-14s %2d %4d %4d | %7.2fu | %9.2f %9.2f %+7.2f%% | %9.1f %9.1f | %+8.3f ms\n",
                   rname, nt, active, uniq, min_us, ref_us, new_us, delta, ref_bw, new_bw, -save_ms);
        }
    }

    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaStreamDestroy(stream);
    cudaFree(d_W); cudaFree(d_X); cudaFree(d_ids); cudaFree(d_Y); cudaFree(d_q8_ref); cudaFree(d_scratch); cudaFree(d_flush);
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--identity-only") == 0) {
            run_bench = false;
        }
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        fprintf(stderr, "No CUDA device found\n");
        return 1;
    }
    printf("Device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    // 1. Identity suite across n_tok = 1,2,3,4,6,8 (with dupes + skipped/OOB slots)
    for (int nt : {1, 2, 3, 4, 6, 8}) {
        const int n_ids = 10, n_exp = 32;
        std::vector<int32_t> ids((size_t) nt * n_ids);
        for (int i = 0; i < nt * n_ids; ++i) {
            const uint64_t r = next_u64() % 18u;
            if (r == 0)      ids[i] = -1;
            else if (r == 1) ids[i] = n_exp + 3;
            else             ids[i] = (int32_t) (r % 9u); // exercises heavy multi-pass dupes
        }
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "M768_K4096_nt%d_dupes_skip", nt);
        if (verify_case(lbl, 768, 4096, n_exp, n_ids, nt, n_ids, n_ids, ids, nt == 3)) return 1;
    }

    // 2. Duplicate expert within a single token (n_tok=1)
    {
        std::vector<int32_t> ids = {2, 2, -1, 2, 5, 2, 2, 16, 0, 2};
        if (verify_case("same_tok_dupes_nt1", 768, 4096, 16, 10, 1, 10, 10, ids, true)) return 1;
    }

    // 3. All-skipped slots
    {
        std::vector<int32_t> ids(30, -1);
        ids[7] = 512;
        if (verify_case("all_skipped_nt3", 768, 4096, 16, 10, 3, 10, 10, ids, false)) return 1;
    }

    // 4. Odd M=767, tail 16-block K=2560, strided ids_stride=14, ne11=1
    {
        const int n_ids = 10, n_tok = 4, ids_stride = 14;
        std::vector<int32_t> ids((size_t) n_tok * ids_stride, -99);
        for (int t = 0; t < n_tok; ++t) {
            for (int s = 0; s < n_ids; ++s) {
                ids[(size_t) t * ids_stride + s] = (s == 8) ? -1 : (int32_t) ((t * 3 + s) % 6);
            }
        }
        if (verify_case("M767_K2560_ne11_1_strided", 767, 2560, 16, n_ids, n_tok, 1, ids_stride, ids, false)) return 1;
    }

    // 5. Production full-512-expert bank spot check (n_tok=3, CUDA graph replay)
    {
        const int n_ids = 10, n_tok = 3;
        std::vector<int32_t> ids((size_t) n_tok * n_ids);
        for (int i = 0; i < n_tok * n_ids; ++i) {
            ids[i] = (i % 6 == 0) ? -1 : (int32_t) (next_u64() % 512u);
        }
        if (verify_case("M768_K4096_512exp_graph", 768, 4096, 512, n_ids, n_tok, n_ids, n_ids, ids, true)) return 1;
    }

    // 5b. Max-routes (128 routes = n_ids=16 x n_tok=8, exercises ballot word m[3] + multi-pass >6 dupes) & nt=1 ne11=1
    {
        const int n_ids = 16, n_tok = 8;
        std::vector<int32_t> ids((size_t) n_tok * n_ids);
        for (int i = 0; i < n_tok * n_ids; ++i) {
            ids[i] = (i % 13 == 0) ? -1 : (int32_t) (next_u64() % 12u);
        }
        if (verify_case("M768_K4096_128routes_m3", 768, 4096, 16, n_ids, n_tok, n_ids, n_ids, ids, false)) return 1;
    }
    {
        std::vector<int32_t> ids = {0, 3, -1, 5, 3, 7, 1, 2, 4, 6};
        if (verify_case("M768_K4096_nt1_ne11_1", 768, 4096, 16, 10, 1, 1, 10, ids, false)) return 1;
    }

    // 6. Microbenchmark
    if (run_bench && bench_suite()) return 1;

    printf("\ntest-mmid-mxfp4-down-cuda: ALL PASS\n");
    return 0;
}
