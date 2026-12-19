// L2-flushed SM86 micro-benchmark & sanity verifier for NANO-CLIMB unit A (mmvq-q8dense, LLAMA_NANO_Q8MV=1).
// Compares achieved DRAM GB/s against the existing Q8A16 baseline (which already avoids separate
// activation quantization and runs on the same Q8-dense GGUF) and legacy mmvq_q8 across Nano shapes (N=1):
//   - mmvq_q8   : legacy ggml_cuda_op_mul_mat_vec_q + quantize_row_q8_1_cuda (with and without quant launch)
//   - q8a16     : current default k_q8a16<1, 2, 1> (f32 activations, no separate quantize launch)
//   - q8dense   : new mmvq-q8dense (F32 activation, CTA split-K / persistent)
//   - grouped   : linear Q+K+V (3072+9216+4608 x 3072) and sparse Q+V+K (4096+256+256 x 3072) vs 3 launches
// Note: NMSE <= 5e-4 here is only a micro-benchmark sanity check; model quality requires same-file
// forced-token (-b 1 -ub 1) KLD qualification against LLAMA_NANO_Q8MV=0.
// Full-model gains also require measuring real route distribution (incl. NORMQ vs concat3), occupancy,
// shared-memory transactions, and barrier stalls on GPU.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"
#include "mmvq.cuh"
#include "mmvq-q8dense.cuh"
#include "q8a16-kern.cuh"
#include "quantize.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#define CUDA_CK(call) do {                                                                               \
    cudaError_t err__ = (call);                                                                          \
    if (err__ != cudaSuccess) {                                                                          \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__));\
        std::exit(1);                                                                                    \
    }                                                                                                    \
} while (0)

// > 32 MiB write scrub to evict GA102's 6 MiB L2 cleanly before each timed launch.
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

static uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char * what) {
    if (a != 0 && b > UINT64_MAX / a) {
        std::fprintf(stderr, "bench-nano-q8mv: 64-bit integer overflow computing %s\n", what);
        std::exit(1);
    }
    return a * b;
}

static uint32_t checked_u32(uint64_t v, const char * what) {
    if (v > (uint64_t) UINT32_MAX) {
        std::fprintf(stderr, "bench-nano-q8mv: uint32 overflow computing %s (%llu)\n",
            what, (unsigned long long) v);
        std::exit(1);
    }
    return (uint32_t) v;
}

static void poison_f32_dev(float * d_ptr, size_t count, cudaStream_t stream) {
    std::vector<float> h_nan(count, std::numeric_limits<float>::quiet_NaN());
    CUDA_CK(cudaMemcpyAsync(d_ptr, h_nan.data(), checked_mul_u64(count, sizeof(float), "poison_bytes"),
        cudaMemcpyHostToDevice, stream));
    CUDA_CK(cudaStreamSynchronize(stream));
}

static void fill_q8_0_host(std::vector<block_q8_0> & out, int64_t M, int64_t K, uint32_t seed) {
    static_assert(sizeof(block_q8_0::d) == sizeof(ggml_fp16_t), "unexpected block_q8_0::d size");
    if (M <= 0 || K <= 0 || (K % QK8_0) != 0) {
        std::fprintf(stderr, "bench-nano-q8mv: invalid Q8_0 dimensions M=%lld K=%lld\n", (long long) M, (long long) K);
        std::exit(1);
    }
    const size_t n_blks = (size_t) checked_mul_u64((uint64_t) M, (uint64_t) (K / QK8_0), "q8_0 blocks");
    out.resize(n_blks);
    uint32_t rng = seed;
    for (size_t b = 0; b < n_blks; ++b) {
        const float       d   = 0.002f + (float) (xorshift32(rng) & 0xFFu) * (0.015f / 255.0f);
        const ggml_fp16_t h16 = ggml_fp32_to_fp16(d);
        std::memcpy(&out[b].d, &h16, sizeof(h16));
        for (int i = 0; i < QK8_0; i += 4) {
            const uint32_t r = xorshift32(rng);
            out[b].qs[i + 0] = (int8_t) ((int) ((r >>  0) & 0xFFu) - 128);
            out[b].qs[i + 1] = (int8_t) ((int) ((r >>  8) & 0xFFu) - 128);
            out[b].qs[i + 2] = (int8_t) ((int) ((r >> 16) & 0xFFu) - 128);
            out[b].qs[i + 3] = (int8_t) ((int) ((r >> 24) & 0xFFu) - 128);
        }
    }
}

static void fill_f32_host(std::vector<float> & out, int64_t K, uint32_t seed) {
    out.resize((size_t) K);
    uint32_t rng = seed;
    for (int64_t i = 0; i < K; ++i) {
        const float u = (float) ((int32_t) (xorshift32(rng) & 0xFFFFu) - 32768) * (1.0f / 16384.0f);
        out[(size_t) i] = u;
    }
}

struct err_stats {
    double nmse;
    double max_abs;
    int    ref_nonfinite;
    int    got_nonfinite;
    bool   ok;
};

static err_stats compare_f32(const std::vector<float> & ref, const std::vector<float> & got) {
    if (ref.size() != got.size() || ref.empty()) {
        return { std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), 1, 1, false };
    }
    double sum_err2 = 0.0;
    double sum_ref2 = 0.0;
    double max_abs  = 0.0;
    int    ref_nf   = 0;
    int    got_nf   = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const bool r_fin = std::isfinite(ref[i]);
        const bool g_fin = std::isfinite(got[i]);
        if (!r_fin) {
            ++ref_nf;
        }
        if (!g_fin) {
            ++got_nf;
        }
        if (!r_fin || !g_fin) {
            continue;
        }
        const double d = (double) got[i] - (double) ref[i];
        sum_err2 += d * d;
        sum_ref2 += (double) ref[i] * (double) ref[i];
        const double a = std::fabs(d);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    const double nmse = (sum_ref2 > 0.0) ? (sum_err2 / sum_ref2) : sum_err2;
    // Micro-benchmark sanity bound only; model KLD qualification is a separate same-file GPU gate.
    const bool ok = ref_nf == 0 && got_nf == 0 && std::isfinite(nmse) && std::isfinite(max_abs) && nmse <= 5e-4;
    return { nmse, max_abs, ref_nf, got_nf, ok };
}

template <typename FN>
static float measure_median_us(FN && fn, uint4 * d_flush, size_t flush_vecs, cudaStream_t stream, int warmup = 4, int iters = 25) {
    for (int i = 0; i < warmup; ++i) {
        fn();
        CUDA_CK(cudaGetLastError());
    }
    CUDA_CK(cudaStreamSynchronize(stream));

    std::vector<float> times;
    times.reserve((size_t) iters);
    cudaEvent_t ev0, ev1;
    CUDA_CK(cudaEventCreate(&ev0));
    CUDA_CK(cudaEventCreate(&ev1));
    for (int i = 0; i < iters; ++i) {
        k_flush_l2<<<256, 256, 0, stream>>>(d_flush, flush_vecs);
        CUDA_CK(cudaGetLastError());
        CUDA_CK(cudaEventRecord(ev0, stream));
        fn();
        CUDA_CK(cudaGetLastError());
        CUDA_CK(cudaEventRecord(ev1, stream));
        CUDA_CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CK(cudaEventElapsedTime(&ms, ev0, ev1));
        times.push_back(ms * 1000.0f);
    }
    CUDA_CK(cudaEventDestroy(ev0));
    CUDA_CK(cudaEventDestroy(ev1));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

static void launch_q8a16_single(const void * vx, const float * x, float * dst, int64_t K, int64_t M, cudaStream_t stream) {
    if (M <= 0 || M > (int64_t) (INT_MAX - 64) || K <= 0 || K > (int64_t) INT_MAX) {
        std::fprintf(stderr, "bench-nano-q8mv: invalid q8a16 single dims M=%lld K=%lld\n", (long long) M, (long long) K);
        std::exit(1);
    }
    q8a16_args a{};
    a.n        = 1;
    a.vx[0]    = (const char *) vx;
    a.x[0]     = x;
    a.dst[0]   = dst;
    a.srow[0]  = (int64_t) checked_mul_u64((uint64_t) (K / QK8_0), (uint64_t) sizeof(block_q8_0), "q8a16 srow");
    a.nrows[0] = (int) M;
    const uint32_t blk = checked_u32(((uint64_t) M + 1ull) / 2ull, "q8a16 single grid");
    a.blk_end[0] = blk;
    k_q8a16<1, 2, 1><<<blk, 32, 0, stream>>>(a, (int) (K / QK8_0));
    CUDA_CK(cudaGetLastError());
}

static void launch_q8a16_group3(
        const void * vx0, const void * vx1, const void * vx2,
        const float * x, float * d0, float * d1, float * d2,
        int64_t K, int64_t m0, int64_t m1, int64_t m2, cudaStream_t stream) {
    if (m0 <= 0 || m1 <= 0 || m2 <= 0 ||
            m0 > (int64_t) (INT_MAX - 64) || m1 > (int64_t) (INT_MAX - 64) || m2 > (int64_t) (INT_MAX - 64) ||
            K <= 0 || K > (int64_t) INT_MAX) {
        std::fprintf(stderr, "bench-nano-q8mv: invalid q8a16 group3 dims\n");
        std::exit(1);
    }
    const int64_t srow = (int64_t) checked_mul_u64((uint64_t) (K / QK8_0), (uint64_t) sizeof(block_q8_0), "q8a16 grp srow");
    q8a16_args a{};
    a.n        = 3;
    a.vx[0]    = (const char *) vx0; a.vx[1] = (const char *) vx1; a.vx[2] = (const char *) vx2;
    a.x[0]     = x;                  a.x[1]  = x;                  a.x[2]  = x;
    a.dst[0]   = d0;                 a.dst[1]= d1;                 a.dst[2]= d2;
    a.srow[0]  = srow;               a.srow[1] = srow;             a.srow[2] = srow;
    a.nrows[0] = (int) m0;           a.nrows[1] = (int) m1;        a.nrows[2] = (int) m2;
    uint64_t blk64 = 0;
    blk64 += ((uint64_t) m0 + 1ull) / 2ull; a.blk_end[0] = checked_u32(blk64, "q8a16 grp blk0");
    blk64 += ((uint64_t) m1 + 1ull) / 2ull; a.blk_end[1] = checked_u32(blk64, "q8a16 grp blk1");
    blk64 += ((uint64_t) m2 + 1ull) / 2ull; a.blk_end[2] = checked_u32(blk64, "q8a16 grp blk2");
    k_q8a16<1, 2, 1><<<a.blk_end[2], 32, 0, stream>>>(a, (int) (K / QK8_0));
    CUDA_CK(cudaGetLastError());
}

struct shape_spec {
    const char * name;
    int          cnt_per_tok;
    int64_t      M;
    int64_t      K;
};

int main(int argc, char ** argv) {
    int dev   = 0;
    int iters = 25;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            dev = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = std::max(5, atoi(argv[++i]));
        }
    }

    if (ggml_backend_cuda_get_device_count() <= dev) {
        std::fprintf(stderr, "bench-nano-q8mv: CUDA device %d not available\n", dev);
        return 77;
    }

    CUDA_CK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CUDA_CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Device %d: %s (sm_%d%d, %d SMs, L2 %.1f MiB, iters=%d, L2-flushed, splitk=%s)\n",
        dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
        (double) prop.l2CacheSize / (1024.0 * 1024.0), iters,
        ggml_cuda_q8dense_splitk_enabled() ? "ON(2-pass)" : "OFF(cta_sk/tiled)");
    if (prop.major < 8) {
        std::fprintf(stderr, "bench-nano-q8mv: requires Ampere (sm_80+) GPU\n");
        return 77;
    }

    ggml_backend_t backend = ggml_backend_cuda_init(dev);
    if (!backend) {
        std::fprintf(stderr, "bench-nano-q8mv: ggml_backend_cuda_init failed\n");
        return 1;
    }
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    cudaStream_t stream = cuda_ctx->stream();

    // 48 MiB L2 flush buffer.
    const size_t flush_bytes = 48u << 20;
    const size_t flush_vecs  = flush_bytes / sizeof(uint4);
    uint4 * d_flush = nullptr;
    CUDA_CK(cudaMalloc(&d_flush, flush_bytes));

    // Shared scratch buffers: max K = 12288, max M = 262144, max partials = 16 * 4096 floats.
    const int64_t max_K        = 12288;
    const int64_t max_K_padded = GGML_PAD(max_K, MATRIX_ROW_PADDING);
    const int64_t max_M        = 262144;
    const size_t  partials_n   = 16u * 4096u;

    float * d_x        = nullptr;
    char  * d_xq8      = nullptr;
    float * d_out_new  = nullptr;
    float * d_out_a16  = nullptr;
    float * d_out_mmvq = nullptr;
    float * d_partials = nullptr;
    CUDA_CK(cudaMalloc(&d_x,        (size_t) max_K * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_xq8,      (size_t) (max_K_padded / QK8_1) * sizeof(block_q8_1)));
    CUDA_CK(cudaMalloc(&d_out_new,  (size_t) max_M * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_out_a16,  (size_t) max_M * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_out_mmvq, (size_t) max_M * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_partials, partials_n * sizeof(float)));

    // Complete NemoChonk Nano Q8_0 dense MUL_MAT shape table (from nano-native-mxfp4.gguf + mk_q8dense.py).
    const std::vector<shape_spec> shapes = {
        { "sp  attn_k/v",      16,    256,  3072 },
        { "ffn_latent_down",   28,    768,  3072 },
        { "lin attn_gate",     32,   1536,  3072 },
        { "ffn_latent_up",     28,   3072,   768 },
        { "lin attn_output",   32,   3072,  1536 },
        { "lin attn_q",        32,   3072,  3072 },
        { "shexp_dn+sp_out",   36,   3072,  4096 },
        { "dense ffn_down",     4,   3072, 12288 },
        { "shexp_up+sp_q",     36,   4096,  3072 },
        { "lin attn_v",        32,   4608,  3072 },
        { "lin attn_k",        32,   9216,  3072 },
        { "dense ffn_up",       4,  12288,  3072 },
        { "output.weight",      1, 262144,  3072 },
    };

    std::printf("\n%-17s %7s %6s %7s | %9s %9s %9s %9s | %7s %7s | %9s %9s\n",
        "Shape", "M", "K", "MB",
        "mmvq+q", "mmvq_c", "q8a16", "q8dense",
        "vs_a16", "vs_mmvq",
        "nmse_a16", "nmse_mmvq");
    std::printf("%-17s %7s %6s %7s | %9s %9s %9s %9s | %7s %7s | %9s %9s\n",
        "", "", "", "",
        "(GB/s)", "(GB/s)", "(GB/s)", "(GB/s)",
        "speedup", "speedup",
        "", "");
    std::printf("----------------------------------------------------------------------------------------------------------------------------\n");

    double tot_ms_mmvq_q  = 0.0;
    double tot_ms_mmvq_c  = 0.0;
    double tot_ms_a16     = 0.0;
    double tot_ms_q8dense = 0.0;
    double tot_bytes      = 0.0;

    for (size_t si = 0; si < shapes.size(); ++si) {
        const shape_spec & sp = shapes[si];
        const size_t w_bytes = (size_t) checked_mul_u64(
            checked_mul_u64((uint64_t) sp.M, (uint64_t) (sp.K / QK8_0), "w_blks"),
            (uint64_t) sizeof(block_q8_0), "w_bytes");
        const size_t x_bytes = (size_t) checked_mul_u64((uint64_t) sp.K, sizeof(float), "x_bytes");
        const size_t y_bytes = (size_t) checked_mul_u64((uint64_t) sp.M, sizeof(float), "y_bytes");
        const double total_io_bytes = (double) (w_bytes + x_bytes + y_bytes);

        std::vector<block_q8_0> h_w;
        std::vector<float> h_x;
        fill_q8_0_host(h_w, sp.M, sp.K, (uint32_t) (0x1000u + si * 97u));
        fill_f32_host(h_x, sp.K, (uint32_t) (0x5000u + si * 31u));

        void * d_w = nullptr;
        CUDA_CK(cudaMalloc(&d_w, w_bytes));
        CUDA_CK(cudaMemcpyAsync(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CK(cudaMemcpyAsync(d_x, h_x.data(), x_bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CK(cudaStreamSynchronize(stream));

        // Dummy tensor descriptors for ggml_cuda_op_mul_mat_vec_q (reads ne[0], type, dst->ne[0]).
        ggml_tensor t_src0{};
        t_src0.type  = GGML_TYPE_Q8_0;
        t_src0.ne[0] = sp.K;
        t_src0.ne[1] = sp.M;
        t_src0.ne[2] = 1;
        t_src0.ne[3] = 1;
        ggml_tensor t_src1{};
        t_src1.type  = GGML_TYPE_F32;
        t_src1.ne[0] = sp.K;
        t_src1.ne[1] = 1;
        ggml_tensor t_dst{};
        t_dst.type   = GGML_TYPE_F32;
        t_dst.ne[0]  = sp.M;
        t_dst.ne[1]  = 1;

        const int64_t K_pad = GGML_PAD(sp.K, MATRIX_ROW_PADDING);

        auto run_mmvq_q = [&]() {
            quantize_row_q8_1_cuda(d_x, nullptr, d_xq8, GGML_TYPE_Q8_0, sp.K, sp.K, sp.K, sp.K, K_pad, 1, 1, 1, stream);
            CUDA_CK(cudaGetLastError());
            ggml_cuda_op_mul_mat_vec_q(*cuda_ctx, &t_src0, &t_src1, &t_dst, (const char *) d_w, d_x, d_xq8,
                d_out_mmvq, 0, sp.M, 1, K_pad, stream);
            CUDA_CK(cudaGetLastError());
        };
        auto run_mmvq_c = [&]() {
            ggml_cuda_op_mul_mat_vec_q(*cuda_ctx, &t_src0, &t_src1, &t_dst, (const char *) d_w, d_x, d_xq8,
                d_out_mmvq, 0, sp.M, 1, K_pad, stream);
            CUDA_CK(cudaGetLastError());
        };
        auto run_q8a16 = [&]() {
            launch_q8a16_single(d_w, d_x, d_out_a16, sp.K, sp.M, stream);
        };
        auto run_q8dense = [&]() {
            const bool ok = ggml_cuda_q8dense_launch_raw(d_w, d_x, d_out_new, d_partials, partials_n,
                sp.K, sp.M, dev, /*allow_split_k=*/true, stream);
            if (!ok) {
                std::fprintf(stderr, "bench-nano-q8mv: q8dense raw launch returned false on %s\n", sp.name);
                std::exit(1);
            }
            CUDA_CK(cudaGetLastError());
        };

        // Poison output buffers and verify finite references + parity BEFORE any timing.
        poison_f32_dev(d_out_new,  (size_t) sp.M, stream);
        poison_f32_dev(d_out_a16,  (size_t) sp.M, stream);
        poison_f32_dev(d_out_mmvq, (size_t) sp.M, stream);
        run_mmvq_q();
        run_q8a16();
        run_q8dense();
        CUDA_CK(cudaStreamSynchronize(stream));

        std::vector<float> h_new((size_t) sp.M), h_a16((size_t) sp.M), h_mmvq((size_t) sp.M);
        CUDA_CK(cudaMemcpy(h_new.data(),  d_out_new,  y_bytes, cudaMemcpyDeviceToHost));
        CUDA_CK(cudaMemcpy(h_a16.data(),  d_out_a16,  y_bytes, cudaMemcpyDeviceToHost));
        CUDA_CK(cudaMemcpy(h_mmvq.data(), d_out_mmvq, y_bytes, cudaMemcpyDeviceToHost));

        const err_stats e_a16  = compare_f32(h_a16,  h_new);
        const err_stats e_mmvq = compare_f32(h_mmvq, h_new);
        if (!e_a16.ok || !e_mmvq.ok || memcmp(h_a16.data(), h_new.data(), y_bytes)) {
            std::fprintf(stderr,
                "PARITY FAIL on %s (aborting before timings): "
                "a16(nmse=%.6g max=%.6g ref_nf=%d got_nf=%d) mmvq(nmse=%.6g max=%.6g ref_nf=%d got_nf=%d)\n",
                sp.name, e_a16.nmse, e_a16.max_abs, e_a16.ref_nonfinite, e_a16.got_nonfinite,
                e_mmvq.nmse, e_mmvq.max_abs, e_mmvq.ref_nonfinite, e_mmvq.got_nonfinite);
            CUDA_CK(cudaFree(d_w));
            std::exit(1);
        }

        // L2-flushed timing (use fewer iters for giant 855 MB output.weight so total runtime stays < 15 s).
        const int shape_iters = (sp.M >= 131072) ? std::min(iters, 15) : iters;
        const float us_mmvq_q  = measure_median_us(run_mmvq_q,  d_flush, flush_vecs, stream, 4, shape_iters);
        const float us_mmvq_c  = measure_median_us(run_mmvq_c,  d_flush, flush_vecs, stream, 4, shape_iters);
        const float us_a16     = measure_median_us(run_q8a16,   d_flush, flush_vecs, stream, 4, shape_iters);
        const float us_q8dense = measure_median_us(run_q8dense, d_flush, flush_vecs, stream, 4, shape_iters);

        const double gb_mmvq_q  = (total_io_bytes / 1e9) / ((double) us_mmvq_q  / 1e6);
        const double gb_mmvq_c  = (total_io_bytes / 1e9) / ((double) us_mmvq_c  / 1e6);
        const double gb_a16     = (total_io_bytes / 1e9) / ((double) us_a16     / 1e6);
        const double gb_q8dense = (total_io_bytes / 1e9) / ((double) us_q8dense / 1e6);

        std::printf("%-17s %7lld %6lld %7.2f | %9.1f %9.1f %9.1f %9.1f | %6.2fx %6.2fx | %9.6f %9.6f\n",
            sp.name, (long long) sp.M, (long long) sp.K, (double) w_bytes / 1e6,
            gb_mmvq_q, gb_mmvq_c, gb_a16, gb_q8dense,
            (double) us_a16 / (double) us_q8dense,
            (double) us_mmvq_q / (double) us_q8dense,
            e_a16.nmse, e_mmvq.nmse);

        tot_ms_mmvq_q  += (double) sp.cnt_per_tok * (double) us_mmvq_q  / 1000.0;
        tot_ms_mmvq_c  += (double) sp.cnt_per_tok * (double) us_mmvq_c  / 1000.0;
        tot_ms_a16     += (double) sp.cnt_per_tok * (double) us_a16     / 1000.0;
        tot_ms_q8dense += (double) sp.cnt_per_tok * (double) us_q8dense / 1000.0;
        tot_bytes      += (double) sp.cnt_per_tok * (double) w_bytes;

        CUDA_CK(cudaFree(d_w));
    }

    std::printf("----------------------------------------------------------------------------------------------------------------------------\n");
    std::printf("Weighted full-token Q8_0 dense (4.378 GB, standalone launches):\n");
    std::printf("  mmvq+quant : %6.3f ms/tok (%6.1f GB/s eff)\n", tot_ms_mmvq_q,  (tot_bytes / 1e9) / (tot_ms_mmvq_q  / 1e3));
    std::printf("  mmvq_cached: %6.3f ms/tok (%6.1f GB/s eff)\n", tot_ms_mmvq_c,  (tot_bytes / 1e9) / (tot_ms_mmvq_c  / 1e3));
    std::printf("  q8a16      : %6.3f ms/tok (%6.1f GB/s eff)\n", tot_ms_a16,     (tot_bytes / 1e9) / (tot_ms_a16     / 1e3));
    std::printf("  q8dense    : %6.3f ms/tok (%6.1f GB/s eff)  [%.2fx vs q8a16, %.2fx vs mmvq+quant]\n",
        tot_ms_q8dense, (tot_bytes / 1e9) / (tot_ms_q8dense / 1e3),
        tot_ms_a16 / tot_ms_q8dense, tot_ms_mmvq_q / tot_ms_q8dense);

    // Grouped sibling Q+K+V benchmarks (linear: 3072+9216+4608 x 3072; sparse: 4096+256+256 x 3072).
    struct grp_spec {
        const char * name;
        int64_t m0, m1, m2, K;
    };
    const std::vector<grp_spec> grps = {
        { "lin Q+K+V (32x)", 3072, 9216, 4608, 3072 },
        { "sp  Q+V+K  (8x)", 4096,  256,  256, 3072 },
    };

    std::printf("\nGrouped Sibling Q+K+V (1 launch vs 3 separate launches):\n");
    std::printf("%-17s %7s | %10s %10s %10s %10s | %9s\n",
        "Group", "MB", "a16_3x", "a16_grp", "q8d_3x", "q8d_grp", "nmse_a16");
    std::printf("-----------------------------------------------------------------------------------------------\n");

    for (size_t gi = 0; gi < grps.size(); ++gi) {
        const grp_spec & gs = grps[gi];
        const int64_t ms[3] = { gs.m0, gs.m1, gs.m2 };
        const int64_t tot_m = gs.m0 + gs.m1 + gs.m2;
        const size_t  b0 = (size_t) checked_mul_u64(checked_mul_u64((uint64_t) gs.m0, (uint64_t) (gs.K / QK8_0), "grp b0"), sizeof(block_q8_0), "grp b0B");
        const size_t  b1 = (size_t) checked_mul_u64(checked_mul_u64((uint64_t) gs.m1, (uint64_t) (gs.K / QK8_0), "grp b1"), sizeof(block_q8_0), "grp b1B");
        const size_t  b2 = (size_t) checked_mul_u64(checked_mul_u64((uint64_t) gs.m2, (uint64_t) (gs.K / QK8_0), "grp b2"), sizeof(block_q8_0), "grp b2B");
        const double  io = (double) (b0 + b1 + b2 + (size_t) gs.K * sizeof(float) + (size_t) tot_m * sizeof(float));

        std::vector<block_q8_0> hw0, hw1, hw2;
        std::vector<float> hx;
        fill_q8_0_host(hw0, gs.m0, gs.K, (uint32_t) (0x9000u + gi * 10u + 0u));
        fill_q8_0_host(hw1, gs.m1, gs.K, (uint32_t) (0x9000u + gi * 10u + 1u));
        fill_q8_0_host(hw2, gs.m2, gs.K, (uint32_t) (0x9000u + gi * 10u + 2u));
        fill_f32_host(hx, gs.K, (uint32_t) (0xA000u + gi));

        void * dw0 = nullptr, * dw1 = nullptr, * dw2 = nullptr;
        CUDA_CK(cudaMalloc(&dw0, b0));
        CUDA_CK(cudaMalloc(&dw1, b1));
        CUDA_CK(cudaMalloc(&dw2, b2));
        CUDA_CK(cudaMemcpyAsync(dw0, hw0.data(), b0, cudaMemcpyHostToDevice, stream));
        CUDA_CK(cudaMemcpyAsync(dw1, hw1.data(), b1, cudaMemcpyHostToDevice, stream));
        CUDA_CK(cudaMemcpyAsync(dw2, hw2.data(), b2, cudaMemcpyHostToDevice, stream));
        CUDA_CK(cudaMemcpyAsync(d_x, hx.data(), (size_t) gs.K * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CK(cudaStreamSynchronize(stream));

        const void * vxs[3] = { dw0, dw1, dw2 };
        float * dsts_new[3] = { d_out_new, d_out_new + gs.m0, d_out_new + gs.m0 + gs.m1 };
        float * dsts_a16[3] = { d_out_a16, d_out_a16 + gs.m0, d_out_a16 + gs.m0 + gs.m1 };

        auto run_a16_3x = [&]() {
            launch_q8a16_single(dw0, d_x, dsts_a16[0], gs.K, gs.m0, stream);
            launch_q8a16_single(dw1, d_x, dsts_a16[1], gs.K, gs.m1, stream);
            launch_q8a16_single(dw2, d_x, dsts_a16[2], gs.K, gs.m2, stream);
        };
        auto run_a16_grp = [&]() {
            launch_q8a16_group3(dw0, dw1, dw2, d_x, dsts_a16[0], dsts_a16[1], dsts_a16[2], gs.K, gs.m0, gs.m1, gs.m2, stream);
        };
        auto run_q8d_3x = [&]() {
            if (!ggml_cuda_q8dense_launch_raw(dw0, d_x, dsts_new[0], d_partials, partials_n, gs.K, gs.m0, dev, true, stream) ||
                !ggml_cuda_q8dense_launch_raw(dw1, d_x, dsts_new[1], d_partials, partials_n, gs.K, gs.m1, dev, true, stream) ||
                !ggml_cuda_q8dense_launch_raw(dw2, d_x, dsts_new[2], d_partials, partials_n, gs.K, gs.m2, dev, true, stream)) {
                std::fprintf(stderr, "bench-nano-q8mv: q8d_3x raw launch returned false on %s\n", gs.name);
                std::exit(1);
            }
            CUDA_CK(cudaGetLastError());
        };
        auto run_q8d_grp = [&]() {
            if (!ggml_cuda_q8dense_launch_group_raw(vxs, d_x, dsts_new, ms, 3, gs.K, dev, stream)) {
                std::fprintf(stderr, "bench-nano-q8mv: q8d_grp raw launch returned false on %s\n", gs.name);
                std::exit(1);
            }
            CUDA_CK(cudaGetLastError());
        };

        // Poison buffers and verify BOTH grouped and 3x standalone launches BEFORE any timing.
        const size_t grp_out_bytes = (size_t) checked_mul_u64((uint64_t) tot_m, sizeof(float), "grp out bytes");
        std::vector<float> h_new((size_t) tot_m), h_a16((size_t) tot_m);

        poison_f32_dev(d_out_new, (size_t) tot_m, stream);
        poison_f32_dev(d_out_a16, (size_t) tot_m, stream);
        run_a16_grp();
        run_q8d_grp();
        CUDA_CK(cudaStreamSynchronize(stream));
        CUDA_CK(cudaMemcpy(h_new.data(), d_out_new, grp_out_bytes, cudaMemcpyDeviceToHost));
        CUDA_CK(cudaMemcpy(h_a16.data(), d_out_a16, grp_out_bytes, cudaMemcpyDeviceToHost));
        const err_stats eg = compare_f32(h_a16, h_new);
        if (!eg.ok || memcmp(h_a16.data(), h_new.data(), grp_out_bytes)) {
            std::fprintf(stderr,
                "GROUP PARITY FAIL on %s (aborting before timings): nmse=%.6g max=%.6g ref_nf=%d got_nf=%d\n",
                gs.name, eg.nmse, eg.max_abs, eg.ref_nonfinite, eg.got_nonfinite);
            CUDA_CK(cudaFree(dw0));
            CUDA_CK(cudaFree(dw1));
            CUDA_CK(cudaFree(dw2));
            std::exit(1);
        }

        poison_f32_dev(d_out_new, (size_t) tot_m, stream);
        poison_f32_dev(d_out_a16, (size_t) tot_m, stream);
        run_a16_3x();
        run_q8d_3x();
        CUDA_CK(cudaStreamSynchronize(stream));
        CUDA_CK(cudaMemcpy(h_new.data(), d_out_new, grp_out_bytes, cudaMemcpyDeviceToHost));
        CUDA_CK(cudaMemcpy(h_a16.data(), d_out_a16, grp_out_bytes, cudaMemcpyDeviceToHost));
        const err_stats e3x = compare_f32(h_a16, h_new);
        if (!e3x.ok || memcmp(h_a16.data(), h_new.data(), grp_out_bytes)) {
            std::fprintf(stderr,
                "GROUP 3X PARITY FAIL on %s (aborting before timings): nmse=%.6g max=%.6g ref_nf=%d got_nf=%d\n",
                gs.name, e3x.nmse, e3x.max_abs, e3x.ref_nonfinite, e3x.got_nonfinite);
            CUDA_CK(cudaFree(dw0));
            CUDA_CK(cudaFree(dw1));
            CUDA_CK(cudaFree(dw2));
            std::exit(1);
        }

        const float us_a16_3x  = measure_median_us(run_a16_3x,  d_flush, flush_vecs, stream, 4, iters);
        const float us_a16_grp = measure_median_us(run_a16_grp, d_flush, flush_vecs, stream, 4, iters);
        const float us_q8d_3x  = measure_median_us(run_q8d_3x,  d_flush, flush_vecs, stream, 4, iters);
        const float us_q8d_grp = measure_median_us(run_q8d_grp, d_flush, flush_vecs, stream, 4, iters);

        std::printf("%-17s %7.2f | %7.1f GB/s %7.1f GB/s %7.1f GB/s %7.1f GB/s | %9.6f\n",
            gs.name, (double) (b0 + b1 + b2) / 1e6,
            (io / 1e9) / ((double) us_a16_3x  / 1e6),
            (io / 1e9) / ((double) us_a16_grp / 1e6),
            (io / 1e9) / ((double) us_q8d_3x  / 1e6),
            (io / 1e9) / ((double) us_q8d_grp / 1e6),
            eg.nmse);

        CUDA_CK(cudaFree(dw0));
        CUDA_CK(cudaFree(dw1));
        CUDA_CK(cudaFree(dw2));
    }

    CUDA_CK(cudaFree(d_flush));
    CUDA_CK(cudaFree(d_x));
    CUDA_CK(cudaFree(d_xq8));
    CUDA_CK(cudaFree(d_out_new));
    CUDA_CK(cudaFree(d_out_a16));
    CUDA_CK(cudaFree(d_out_mmvq));
    CUDA_CK(cudaFree(d_partials));
    ggml_backend_free(backend);

    std::printf("\nbench-nano-q8mv: ALL PARITY CHECKS PASSED.\n");
    return 0;
}
