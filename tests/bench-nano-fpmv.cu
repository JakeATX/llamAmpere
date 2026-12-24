// L2-flushed SM86 micro-benchmark and parity verifier for GGML_CUDA_NANO_FPMV=1 (nano-fpmv.cu).
// Compares dedicated FP32/BF16 matvec kernels against:
//   - FP64 CPU oracle (exact mathematical ground truth)
//   - Generic default ggml-cuda path (mul_mat_vec_f / mul_mat_f / cuBLAS via ggml_cuda_mul_mat)
//   - N-invariance (0-ULP bit-identity of each column across N = 1, 2, 3, 4)
//   - Tail/edge M safety (M = 1, 3, 5, 7, 17, 33) + non-contiguous stride checks + out-of-bounds canary
//   - L2-flushed timing (us/launch and achieved weight GB/s) across all 9 Nano FP matvec shapes at N = 1, 3, 4,
//     plus R/NT/RW ablation sweep and b04-weighted per-round ms estimate.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"
#include "common.cuh"
#include "mmf.cuh"
#include "mmvf.cuh"
#include "nano-fpmv.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#define CUDA_CK(call) do {                                                                                \
    cudaError_t err__ = (call);                                                                           \
    if (err__ != cudaSuccess) {                                                                           \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        std::exit(1);                                                                                     \
    }                                                                                                     \
} while (0)

// 32 MiB write scrub to evict GA102's 6 MiB L2 cleanly before each timed launch.
static __global__ void k_flush_l2(uint4 * buf, size_t n_vec) {
    const size_t idx    = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_vec; i += stride) {
        buf[i] = make_uint4(0xdeadbeefu, (uint32_t) i, 0x12345678u, 0x9abcdef0u);
    }
}

static uint32_t xorshift32(uint32_t & s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static float rand_sym(uint32_t & rng, float scale) {
    const float u = (float) (xorshift32(rng) & 0xFFFFFFu) / (float) 0x800000u - 1.0f;
    return u * scale;
}

static uint16_t f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct err_metrics {
    double max_abs = 0.0;
    double nmse    = 0.0;
    int    max_ulp = 0;
    int    n_nan   = 0;
};

static err_metrics compare_f32(const float * a, const float * b, size_t n) {
    err_metrics m;
    double sum_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            ++m.n_nan;
            continue;
        }
        const double d = (double) a[i] - (double) b[i];
        const double ad = std::fabs(d);
        if (ad > m.max_abs) {
            m.max_abs = ad;
        }
        sum_sq += d * d;
        ref_sq += (double) b[i] * (double) b[i];
        uint32_t ua, ub;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            int32_t sa = (ua & 0x80000000u) ? (int32_t) (0x80000000u - ua) : (int32_t) ua;
            int32_t sb = (ub & 0x80000000u) ? (int32_t) (0x80000000u - ub) : (int32_t) ub;
            const int64_t du = std::llabs((int64_t) sa - (int64_t) sb);
            const int ulp = du > INT32_MAX ? INT32_MAX : (int) du;
            if (ulp > m.max_ulp) {
                m.max_ulp = ulp;
            }
        }
    }
    m.nmse = ref_sq > 0.0 ? (sum_sq / ref_sq) : sum_sq;
    return m;
}

static void cpu_ref_bf16(const uint16_t * w, const float * y, float * dst,
                         int M, int K, int N, int64_t sr, int64_t sy, int64_t sd) {
    for (int j = 0; j < N; ++j) {
        const float * yj = y + j * sy;
        float * dj = dst + j * sd;
        for (int r = 0; r < M; ++r) {
            const uint16_t * wr = w + r * sr;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += (double) bf16_to_f32(wr[k]) * (double) yj[k];
            }
            dj[r] = (float) acc;
        }
    }
}

static void cpu_ref_f32(const float * w, const float * y, float * dst,
                        int M, int K, int N, int64_t sr, int64_t sy, int64_t sd) {
    for (int j = 0; j < N; ++j) {
        const float * yj = y + j * sy;
        float * dj = dst + j * sd;
        for (int r = 0; r < M; ++r) {
            const float * wr = w + r * sr;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += (double) wr[k] * (double) yj[k];
            }
            dj[r] = (float) acc;
        }
    }
}

static bool run_parity_case(ggml_type type, int M, int K, int N,
                            int pad_row_elems, int pad_y_elems, int pad_dst_elems,
                            int force_r, int force_nt, int force_rw,
                            cudaStream_t stream, uint32_t seed) {
    const int64_t sr = K + pad_row_elems;
    const int64_t sy = K + pad_y_elems;
    const int64_t sd = M + pad_dst_elems;
    const size_t  canary_elems = 128;

    uint32_t rng = seed;
    std::vector<float> h_y((size_t) N * (size_t) sy, 0.0f);
    for (int j = 0; j < N; ++j) {
        for (int k = 0; k < K; ++k) {
            h_y[(size_t) j * sy + k] = rand_sym(rng, 1.0f);
        }
    }

    std::vector<float> h_ref((size_t) N * (size_t) sd, 0.0f);
    std::vector<float> h_got((size_t) N * (size_t) sd + canary_elems, 0.0f);

    void *  d_w   = nullptr;
    float * d_y   = nullptr;
    float * d_dst = nullptr;
    CUDA_CK(cudaMalloc(&d_y, h_y.size() * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_dst, h_got.size() * sizeof(float)));
    CUDA_CK(cudaMemcpyAsync(d_y, h_y.data(), h_y.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    // Poison dst + tail canary with a known sentinel
    const float canary = -1337.25f;
    std::fill(h_got.begin(), h_got.end(), canary);
    CUDA_CK(cudaMemcpyAsync(d_dst, h_got.data(), h_got.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    if (type == GGML_TYPE_BF16) {
        std::vector<uint16_t> h_w((size_t) M * (size_t) sr, 0);
        for (int r = 0; r < M; ++r) {
            for (int k = 0; k < K; ++k) {
                h_w[(size_t) r * sr + k] = f32_to_bf16_rn(rand_sym(rng, 0.25f));
            }
        }
        cpu_ref_bf16(h_w.data(), h_y.data(), h_ref.data(), M, K, N, sr, sy, sd);

        CUDA_CK(cudaMalloc(&d_w, h_w.size() * sizeof(uint16_t)));
        CUDA_CK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        if (K == 3072) {
            ggml_cuda_nano_fpmv_launch_bf16_k3072((const nv_bfloat16 *) d_w, d_y, d_dst, M, N, sr, sy, sd, stream, force_r);
        } else {
            ggml_cuda_nano_fpmv_launch_bf16_k768((const nv_bfloat16 *) d_w, d_y, d_dst, M, N, sr, sy, sd, stream, force_rw);
        }
    } else {
        std::vector<float> h_w((size_t) M * (size_t) sr, 0.0f);
        for (int r = 0; r < M; ++r) {
            for (int k = 0; k < K; ++k) {
                h_w[(size_t) r * sr + k] = rand_sym(rng, 0.25f);
            }
        }
        cpu_ref_f32(h_w.data(), h_y.data(), h_ref.data(), M, K, N, sr, sy, sd);

        CUDA_CK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
        CUDA_CK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        ggml_cuda_nano_fpmv_launch_f32_k3072((const float *) d_w, d_y, d_dst, M, N, sr, sy, sd, stream, force_r, force_nt);
    }

    CUDA_CK(cudaGetLastError());
    CUDA_CK(cudaMemcpyAsync(h_got.data(), d_dst, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CK(cudaStreamSynchronize(stream));

    bool ok = true;
    // Check canary untouched
    for (size_t i = (size_t) N * (size_t) sd; i < h_got.size(); ++i) {
        if (h_got[i] != canary) {
            std::fprintf(stderr, "FAIL OOB canary clobbered at +%zu (type=%s M=%d K=%d N=%d)\n",
                    i - (size_t) N * (size_t) sd, ggml_type_name(type), M, K, N);
            ok = false;
            break;
        }
    }
    // Check stride padding untouched + extract active M*N elements
    std::vector<float> got_act((size_t) M * N), ref_act((size_t) M * N);
    for (int j = 0; j < N; ++j) {
        for (int r = 0; r < M; ++r) {
            got_act[(size_t) j * M + r] = h_got[(size_t) j * sd + r];
            ref_act[(size_t) j * M + r] = h_ref[(size_t) j * sd + r];
        }
        for (int r = M; r < (int) sd; ++r) {
            if (h_got[(size_t) j * sd + r] != canary) {
                std::fprintf(stderr, "FAIL stride pad clobbered at col=%d row=%d (type=%s M=%d K=%d N=%d)\n",
                        j, r, ggml_type_name(type), M, K, N);
                ok = false;
                break;
            }
        }
    }

    const err_metrics em = compare_f32(got_act.data(), ref_act.data(), got_act.size());
    if (em.n_nan > 0 || em.max_abs > 5e-5 || em.nmse > 1e-11) {
        std::fprintf(stderr, "FAIL parity type=%s M=%d K=%d N=%d (r=%d nt=%d rw=%d): nan=%d max_abs=%.3e nmse=%.3e\n",
                ggml_type_name(type), M, K, N, force_r, force_nt, force_rw, em.n_nan, em.max_abs, em.nmse);
        ok = false;
    }

    // Check 0-ULP bit-identity of each column against N=1 launch when pad == 0 and N > 1
    if (ok && N > 1 && pad_row_elems == 0 && pad_y_elems == 0 && pad_dst_elems == 0) {
        std::vector<float> h_n1(M);
        float * d_n1 = nullptr;
        CUDA_CK(cudaMalloc(&d_n1, (size_t) M * sizeof(float)));
        for (int j = 0; j < N; ++j) {
            const float * d_yj = d_y + (size_t) j * sy;
            if (type == GGML_TYPE_BF16 && K == 3072) {
                ggml_cuda_nano_fpmv_launch_bf16_k3072((const nv_bfloat16 *) d_w, d_yj, d_n1, M, 1, sr, sy, M, stream, force_r);
            } else if (type == GGML_TYPE_BF16 && K == 768) {
                ggml_cuda_nano_fpmv_launch_bf16_k768((const nv_bfloat16 *) d_w, d_yj, d_n1, M, 1, sr, sy, M, stream, force_rw);
            } else {
                ggml_cuda_nano_fpmv_launch_f32_k3072((const float *) d_w, d_yj, d_n1, M, 1, sr, sy, M, stream, force_r, force_nt);
            }
            CUDA_CK(cudaMemcpyAsync(h_n1.data(), d_n1, (size_t) M * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CK(cudaStreamSynchronize(stream));
            const err_metrics bi = compare_f32(got_act.data() + (size_t) j * M, h_n1.data(), M);
            if (bi.max_ulp != 0 || bi.n_nan != 0) {
                std::fprintf(stderr, "FAIL N-invariance type=%s M=%d K=%d N=%d col=%d: max_ulp=%d max_abs=%.3e\n",
                        ggml_type_name(type), M, K, N, j, bi.max_ulp, bi.max_abs);
                ok = false;
                break;
            }
        }
        CUDA_CK(cudaFree(d_n1));
    }

    CUDA_CK(cudaFree(d_w));
    CUDA_CK(cudaFree(d_y));
    CUDA_CK(cudaFree(d_dst));
    return ok;
}

struct nano_shape {
    const char * name;
    ggml_type    type;
    int          K;
    int          M;
    int          verify_ops_per_rd;
    int          draft_ops_per_step;
};

static const nano_shape k_nano_shapes[] = {
    { "ffn_latent_down",  GGML_TYPE_BF16, 3072,  768, 28, 1 },
    { "ffn_gate_inp",     GGML_TYPE_F32,  3072,  512, 28, 1 },
    { "ffn_latent_up",    GGML_TYPE_BF16,  768, 3072, 28, 1 },
    { "attn_k_v",         GGML_TYPE_BF16, 3072,  256, 16, 2 },
    { "indexer.attn_q_b", GGML_TYPE_BF16, 3072,  512,  8, 1 },
    { "indexer.attn_k",   GGML_TYPE_BF16, 3072,  128,  8, 1 },
    { "ssm_beta",         GGML_TYPE_BF16, 3072,   72, 32, 0 },
    { "ssm_alpha",        GGML_TYPE_BF16, 3072,   24, 32, 0 },
    { "indexer.proj",     GGML_TYPE_F32,  3072,    4,  8, 1 },
};

// Benchmark one kernel lambda with 32 MiB L2 flush before every timed launch; return median us.
template <typename LaunchFn>
static double bench_us_flushed(uint4 * d_flush, size_t n_flush_vec, cudaStream_t stream,
                               int warmup, int iters, LaunchFn && fn) {
    for (int i = 0; i < warmup; ++i) {
        k_flush_l2<<<256, 256, 0, stream>>>(d_flush, n_flush_vec);
        fn();
    }
    CUDA_CK(cudaStreamSynchronize(stream));

    cudaEvent_t ev0, ev1;
    CUDA_CK(cudaEventCreate(&ev0));
    CUDA_CK(cudaEventCreate(&ev1));
    std::vector<float> times(iters, 0.0f);
    for (int i = 0; i < iters; ++i) {
        k_flush_l2<<<256, 256, 0, stream>>>(d_flush, n_flush_vec);
        CUDA_CK(cudaEventRecord(ev0, stream));
        fn();
        CUDA_CK(cudaEventRecord(ev1, stream));
        CUDA_CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CK(cudaEventElapsedTime(&ms, ev0, ev1));
        times[i] = ms * 1000.0f;
    }
    CUDA_CK(cudaEventDestroy(ev0));
    CUDA_CK(cudaEventDestroy(ev1));
    std::sort(times.begin(), times.end());
    return (double) times[iters / 2];
}

// Run one graph MUL_MAT via ggml CUDA backend (uses exact default dispatch: mmvf / mmf / cuBLAS when NANO_FPMV=0).
struct ggml_mm_runner {
    ggml_backend_t        backend = nullptr;
    ggml_backend_buffer_t w_buf   = nullptr;
    ggml_backend_buffer_t x_buf   = nullptr;
    ggml_backend_buffer_t c_buf   = nullptr;
    ggml_context *        ctx     = nullptr;
    ggml_tensor *         w       = nullptr;
    ggml_tensor *         x       = nullptr;
    ggml_tensor *         dst     = nullptr;
    ggml_cgraph *         gf      = nullptr;

    void init(ggml_backend_t b, ggml_type wt, int K, int M, int N, const void * h_w, const float * h_x) {
        backend = b;
        const size_t meta_sz = ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 4096;
        ggml_init_params p = { meta_sz, nullptr, true };
        ctx = ggml_init(p);
        w = ggml_new_tensor_2d(ctx, wt, K, M);
        x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        dst = ggml_mul_mat(ctx, w, x);
        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);

        w_buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(w, h_w, 0, ggml_nbytes(w));
        ggml_backend_tensor_set(x, h_x, 0, ggml_nbytes(x));
    }

    void run_sync(std::vector<float> & out) {
        ggml_backend_graph_compute(backend, gf);
        out.resize(ggml_nelements(dst));
        ggml_backend_tensor_get(dst, out.data(), 0, ggml_nbytes(dst));
    }

    ~ggml_mm_runner() {
        if (w_buf) ggml_backend_buffer_free(w_buf);
        if (ctx)   ggml_free(ctx);
    }
};

int main(int argc, char ** argv) {
    int iters = 40;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        }
    }

    int dev = 0;
    CUDA_CK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("bench-nano-fpmv: GPU=%s cc=%d.%d SMs=%d memClk=%dMHz bus=%dbit iters=%d\n",
            prop.name, prop.major, prop.minor, prop.multiProcessorCount,
            prop.memoryClockRate / 1000, prop.memoryBusWidth, iters);

    cudaStream_t stream = nullptr;
    CUDA_CK(cudaStreamCreate(&stream));

    // =========================================================================
    // Part 1: Exhaustive parity + N-invariance + OOB canary + strided checks
    // =========================================================================
    std::printf("\n=== PART 1: PARITY, N-INVARIANCE, STRIDE & CANARY AUDIT ===\n");
    int n_pass = 0;
    int n_fail = 0;

    auto check = [&](ggml_type t, int M, int K, int N, int pr, int py, int pd, int fr, int fnt, int frw, uint32_t seed) {
        if (run_parity_case(t, M, K, N, pr, py, pd, fr, fnt, frw, stream, seed)) {
            ++n_pass;
        } else {
            ++n_fail;
        }
    };

    const int edge_Ms[] = { 1, 3, 5, 7, 17, 33 };
    for (int N = 1; N <= 4; ++N) {
        // All 9 Nano shapes with default policy + all R/NT/RW variants
        for (const auto & s : k_nano_shapes) {
            check(s.type, s.M, s.K, N, 0, 0, 0, 0, 0, 0, 100u + (uint32_t) s.M * 7u + (uint32_t) N);
            if (s.type == GGML_TYPE_BF16 && s.K == 3072) {
                for (int r : {1, 2, 4}) {
                    check(s.type, s.M, s.K, N, 0, 0, 0, r, 0, 0, 200u + (uint32_t) s.M + (uint32_t) r * 13u + (uint32_t) N);
                }
            } else if (s.type == GGML_TYPE_F32 && s.K == 3072) {
                for (int nt : {128, 256}) {
                    for (int r : {1, 2, 4}) {
                        check(s.type, s.M, s.K, N, 0, 0, 0, r, nt, 0, 300u + (uint32_t) s.M + (uint32_t) nt + (uint32_t) r + (uint32_t) N);
                    }
                }
            } else if (s.type == GGML_TYPE_BF16 && s.K == 768) {
                for (int rw : {1, 2, 4}) {
                    check(s.type, s.M, s.K, N, 0, 0, 0, 0, 0, rw, 400u + (uint32_t) s.M + (uint32_t) rw * 17u + (uint32_t) N);
                }
            }
        }
        // Edge non-multiple-of-R shapes + strided layouts (16-byte aligned row/col padding)
        for (int M : edge_Ms) {
            check(GGML_TYPE_BF16, M, 3072, N, 8, 4, 3, 2, 0, 0, 500u + (uint32_t) M + (uint32_t) N);
            check(GGML_TYPE_BF16, M, 3072, N, 8, 4, 3, 4, 0, 0, 550u + (uint32_t) M + (uint32_t) N);
            check(GGML_TYPE_F32,  M, 3072, N, 4, 4, 5, 2, 256, 0, 600u + (uint32_t) M + (uint32_t) N);
            check(GGML_TYPE_F32,  M, 3072, N, 4, 4, 5, 4, 128, 0, 650u + (uint32_t) M + (uint32_t) N);
            check(GGML_TYPE_BF16, M,  768, N, 8, 4, 7, 0, 0, 2, 700u + (uint32_t) M + (uint32_t) N);
            check(GGML_TYPE_BF16, M,  768, N, 8, 4, 7, 0, 0, 4, 750u + (uint32_t) M + (uint32_t) N);
        }
    }
    std::printf("PARITY RESULT: %d passed, %d failed\n", n_pass, n_fail);
    if (n_fail > 0) {
        return 1;
    }

    // =========================================================================
    // Part 2: Parity & L2-flushed speed vs generic ggml-cuda baseline (flag OFF)
    // =========================================================================
    // Ensure GGML_CUDA_NANO_FPMV is OFF in the ggml backend so ggml_mm_runner runs generic baseline.
    // Note: ggml_cuda_nano_fpmv_enabled() caches getenv on first call; print its state cleanly.
    std::printf("\n=== PART 2: L2-FLUSHED SPEED & GENERIC KERNEL COMPARISON ===\n");
    if (ggml_cuda_nano_fpmv_enabled()) {
        std::printf("WARNING: GGML_CUDA_NANO_FPMV=1 is set in env; run with GGML_CUDA_NANO_FPMV=0 so ggml baseline uses generic kernels!\n");
    }

    ggml_backend_t backend = ggml_backend_cuda_init(dev);
    if (!backend) {
        std::fprintf(stderr, "Failed to init ggml CUDA backend\n");
        return 1;
    }
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    cudaStream_t bstream = cuda_ctx->stream();
    const int cc        = ggml_cuda_info().devices[dev].cc;
    const int warp_size = ggml_cuda_info().devices[dev].warp_size;

    const size_t flush_bytes = 32ull * 1024ull * 1024ull;
    const size_t n_flush_vec = flush_bytes / sizeof(uint4);
    uint4 * d_flush = nullptr;
    CUDA_CK(cudaMalloc(&d_flush, flush_bytes));

    std::printf("%-18s %4s %4s %4s %1s %6s | %8s %7s | %8s %7s | %6s | %9s %9s\n",
            "Tensor", "Type", "K", "M", "N", "Route", "Base_us", "BaseGBs", "FPMV_us", "FPMVGBs", "Spdup", "vsFP64", "vsBase");

    double tot_base_w3 = 0.0, tot_fpmv_w3 = 0.0;
    double tot_base_w4 = 0.0, tot_fpmv_w4 = 0.0;
    double tot_base_d1 = 0.0, tot_fpmv_d1 = 0.0;

    for (const auto & s : k_nano_shapes) {
        for (int N : {1, 3, 4}) {
            uint32_t rng = 9001u + (uint32_t) s.M * 31u + (uint32_t) N;
            std::vector<float> h_y((size_t) N * s.K);
            for (auto & v : h_y) v = rand_sym(rng, 1.0f);

            std::vector<float> h_ref((size_t) N * s.M);
            std::vector<uint16_t> h_w16;
            std::vector<float>    h_w32;
            const void * h_w_ptr = nullptr;
            size_t w_bytes = 0;

            if (s.type == GGML_TYPE_BF16) {
                h_w16.resize((size_t) s.M * s.K);
                for (auto & v : h_w16) v = f32_to_bf16_rn(rand_sym(rng, 0.25f));
                cpu_ref_bf16(h_w16.data(), h_y.data(), h_ref.data(), s.M, s.K, N, s.K, s.K, s.M);
                h_w_ptr = h_w16.data();
                w_bytes = h_w16.size() * sizeof(uint16_t);
            } else {
                h_w32.resize((size_t) s.M * s.K);
                for (auto & v : h_w32) v = rand_sym(rng, 0.25f);
                cpu_ref_f32(h_w32.data(), h_y.data(), h_ref.data(), s.M, s.K, N, s.K, s.K, s.M);
                h_w_ptr = h_w32.data();
                w_bytes = h_w32.size() * sizeof(float);
            }

            // Allocate ggml tensors on the CUDA backend and run generic baseline via ggml_backend_graph_compute for parity
            ggml_mm_runner runner;
            runner.init(backend, s.type, s.K, s.M, N, h_w_ptr, h_y.data());
            std::vector<float> h_base;
            runner.run_sync(h_base);

            // Direct apples-to-apples GPU-only launch of the exact generic kernel on bstream (0 host graph overhead)
            const bool use_mmvf = ggml_cuda_should_use_mmvf(runner.w, cc, warp_size, N);
            const bool use_mmf  = !use_mmvf && ggml_cuda_should_use_mmf(runner.w->type, cc, warp_size, runner.w->ne, runner.w->nb, N, false);
            const char * route_name = use_mmvf ? "mmvf" : (use_mmf ? "mmf" : "cublas");

            const float alpha = 1.0f, beta = 0.0f;
            auto launch_base = [&]() {
                if (use_mmvf) {
                    ggml_cuda_mul_mat_vec_f(*cuda_ctx, runner.w, runner.x, nullptr, runner.dst);
                } else if (use_mmf) {
                    ggml_cuda_mul_mat_f(*cuda_ctx, runner.w, runner.x, nullptr, runner.dst);
                } else {
                    cublasSetStream(cuda_ctx->cublas_handle(), bstream);
                    cublasSgemm(cuda_ctx->cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                            s.M, N, s.K, &alpha,
                            (const float *) runner.w->data, s.K,
                            (const float *) runner.x->data, s.K,
                            &beta, (float *) runner.dst->data, s.M);
                }
            };

            const double base_us = bench_us_flushed(d_flush, n_flush_vec, bstream, 5, iters, launch_base);

            // Dedicated nano-fpmv launch directly on the exact same tensors and stream
            const void *  d_w_ptr   = runner.w->data;
            const float * d_y_ptr   = (const float *) runner.x->data;
            float *       d_dst_ptr = (float *) runner.dst->data;

            auto launch_fpmv = [&](int fr, int fnt, int frw) {
                if (s.type == GGML_TYPE_BF16 && s.K == 3072) {
                    ggml_cuda_nano_fpmv_launch_bf16_k3072((const nv_bfloat16 *) d_w_ptr, d_y_ptr, d_dst_ptr,
                            s.M, N, s.K, s.K, s.M, bstream, fr);
                } else if (s.type == GGML_TYPE_BF16 && s.K == 768) {
                    ggml_cuda_nano_fpmv_launch_bf16_k768((const nv_bfloat16 *) d_w_ptr, d_y_ptr, d_dst_ptr,
                            s.M, N, s.K, s.K, s.M, bstream, frw);
                } else {
                    ggml_cuda_nano_fpmv_launch_f32_k3072((const float *) d_w_ptr, d_y_ptr, d_dst_ptr,
                            s.M, N, s.K, s.K, s.M, bstream, fr, fnt);
                }
            };

            launch_fpmv(0, 0, 0);
            CUDA_CK(cudaStreamSynchronize(bstream));
            std::vector<float> h_fpmv((size_t) N * s.M);
            CUDA_CK(cudaMemcpy(h_fpmv.data(), d_dst_ptr, h_fpmv.size() * sizeof(float), cudaMemcpyDeviceToHost));

            const err_metrics e_ref  = compare_f32(h_fpmv.data(), h_ref.data(), h_ref.size());
            const err_metrics e_base = compare_f32(h_fpmv.data(), h_base.data(), h_base.size());
            if (e_ref.n_nan > 0 || e_ref.max_abs > 5e-5) {
                std::fprintf(stderr, "FAIL live-tensor parity %s N=%d: max_abs=%.3e\n", s.name, N, e_ref.max_abs);
                return 1;
            }

            const double fpmv_us = bench_us_flushed(d_flush, n_flush_vec, bstream, 5, iters, [&]() {
                launch_fpmv(0, 0, 0);
            });

            const double total_bytes = (double) w_bytes + (double) N * (s.K + s.M) * sizeof(float);
            const double base_gbs = total_bytes / (base_us * 1e3);
            const double fpmv_gbs = total_bytes / (fpmv_us * 1e3);

            std::printf("%-18s %4s %4d %4d %1d %6s | %8.2f %7.1f | %8.2f %7.1f | %5.2fx | %9.2e %9.2e\n",
                    s.name, ggml_type_name(s.type), s.K, s.M, N, route_name,
                    base_us, base_gbs, fpmv_us, fpmv_gbs, base_us / fpmv_us,
                    e_ref.max_abs, e_base.max_abs);

            if (N == 3) {
                tot_base_w3 += base_us * s.verify_ops_per_rd / 1000.0;
                tot_fpmv_w3 += fpmv_us * s.verify_ops_per_rd / 1000.0;
            } else if (N == 4) {
                tot_base_w4 += base_us * s.verify_ops_per_rd / 1000.0;
                tot_fpmv_w4 += fpmv_us * s.verify_ops_per_rd / 1000.0;
            } else if (N == 1) {
                tot_base_d1 += base_us * s.draft_ops_per_step / 1000.0;
                tot_fpmv_d1 += fpmv_us * s.draft_ops_per_step / 1000.0;
            }

            // Print tuning ablation on the 4 heaviest shapes at N=3 and N=4
            if ((N == 3 || N == 4) && (s.M >= 256 || s.K == 768)) {
                if (s.type == GGML_TYPE_BF16 && s.K == 3072) {
                    const double u1 = bench_us_flushed(d_flush, n_flush_vec, bstream, 3, iters / 2, [&]() { launch_fpmv(1, 0, 0); });
                    const double u2 = bench_us_flushed(d_flush, n_flush_vec, bstream, 3, iters / 2, [&]() { launch_fpmv(2, 0, 0); });
                    const double u4 = bench_us_flushed(d_flush, n_flush_vec, bstream, 3, iters / 2, [&]() { launch_fpmv(4, 0, 0); });
                    std::printf("    ablation R: R=1 %.2fus  R=2 %.2fus  R=4 %.2fus\n", u1, u2, u4);
                } else if (s.type == GGML_TYPE_F32 && s.K == 3072) {
                    const double a1 = bench_us_flushed(d_flush, n_flush_vec, bstream, 3, iters / 2, [&]() { launch_fpmv(1, 256, 0); });
                    const double a2 = bench_us_flushed(d_flush, n_flush_vec, bstream, 3, iters / 2, [&]() { launch_fpmv(2, 256, 0); });
                    const double a4 = bench_us_flushed(d_flush, n_flush_vec, bstream, 3, iters / 2, [&]() { launch_fpmv(4, 256, 0); });
                    const double b2 = bench_us_flushed(d_flush, n_flush_vec, bstream, 3, iters / 2, [&]() { launch_fpmv(2, 128, 0); });
                    std::printf("    ablation F32: (R=1,NT256)=%.2fus (R=2,NT256)=%.2fus (R=4,NT256)=%.2fus (R=2,NT128)=%.2fus\n", a1, a2, a4, b2);
                } else if (s.type == GGML_TYPE_BF16 && s.K == 768) {
                    const double w1 = bench_us_flushed(d_flush, n_flush_vec, bstream, 3, iters / 2, [&]() { launch_fpmv(0, 0, 1); });
                    const double w2 = bench_us_flushed(d_flush, n_flush_vec, bstream, 3, iters / 2, [&]() { launch_fpmv(0, 0, 2); });
                    const double w4 = bench_us_flushed(d_flush, n_flush_vec, bstream, 3, iters / 2, [&]() { launch_fpmv(0, 0, 4); });
                    std::printf("    ablation K768 RW: RW=1 %.2fus  RW=2 %.2fus  RW=4 %.2fus\n", w1, w2, w4);
                }
            }
        }
    }

    const double w3_frac = 188.0 / 289.0;
    const double w4_frac = 101.0 / 289.0;
    const double tot_base_mix = w3_frac * tot_base_w3 + w4_frac * tot_base_w4 + 2.35 * tot_base_d1;
    const double tot_fpmv_mix = w3_frac * tot_fpmv_w3 + w4_frac * tot_fpmv_w4 + 2.35 * tot_fpmv_d1;

    std::printf("\n=== SOLO SUM SUMMARY (ms/round, L2-flushed) ===\n");
    std::printf("Verify W=3 (188 ops): base=%.3f ms  fpmv=%.3f ms  delta=%+.3f ms\n", tot_base_w3, tot_fpmv_w3, tot_fpmv_w3 - tot_base_w3);
    std::printf("Verify W=4 (188 ops): base=%.3f ms  fpmv=%.3f ms  delta=%+.3f ms\n", tot_base_w4, tot_fpmv_w4, tot_fpmv_w4 - tot_base_w4);
    std::printf("Draft  N=1 (1 step):  base=%.3f ms  fpmv=%.3f ms  delta=%+.3f ms (x2.35 steps = %+.3f ms/rd)\n",
            tot_base_d1, tot_fpmv_d1, tot_fpmv_d1 - tot_base_d1, 2.35 * (tot_fpmv_d1 - tot_base_d1));
    std::printf("b04-weighted total (verify+draft solo): base=%.3f ms  fpmv=%.3f ms  delta=%+.3f ms\n",
            tot_base_mix, tot_fpmv_mix, tot_fpmv_mix - tot_base_mix);
    std::printf("BENCH_NANO_FPMV_PASS\n");

    CUDA_CK(cudaFree(d_flush));
    CUDA_CK(cudaStreamDestroy(stream));
    ggml_backend_free(backend);
    return 0;
}
