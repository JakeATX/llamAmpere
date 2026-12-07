// Unit test and L2-flushed microbench for fused AllReduce + residual ADD (GGML_CUDA_AR_FUSE_ADD=1).
//
// Single-device checks (always run when >= 1 CUDA GPU is available):
//   - Bit-exact verification of ggml_cuda_ar_add_fuse_kernel and ggml_cuda_ar_chunk_fuse_add_kernel
//     against both exact IEEE-754 CPU arithmetic fl(x + fl(p0 + p1)) and a two-step GPU reference.
//   - Sizes: 1, 3, 17, 255, 256, 1023, 2304 (9.2 KB), 5120 (20.5 KB), 9216, 20480,
//     262143 (1 MB - 4 B), 262144 (1 MB), 262145, 10485760 (41.9 MB), 10485763, plus T=1..8 shapes.
//   - Adversarial non-associative floats, card-swap symmetry (p0,p1) == (p1,p0), all 3 aliasing modes.
//   - L2-flushed T=2048 microbench reporting effective GB/s (bytes = X + 2 P + R) vs 936 GB/s
//     and speedup vs unfused two-step add-kernel + separate ADD (bar >= 1.30x).
//
// Multi-GPU checks (also run automatically when >= 2 CUDA GPUs are present):
//   - Live 2-GPU ggml_backend_comm_allreduce_add_tensor (chunked, copy-engine, >32 MB outer chunk),
//     bit-exact parity against the live unfused library path (comm_allreduce + stock GGML_OP_ADD)
//     and an sm_86 FTZ CPU reference (matching ggml-cuda -use_fast_math), cross-card parity,
//     aliasing modes, and full guard-parity decline matrix.

#include "allreduce-fuse.cuh"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CUDA_CK(call) do {                                                                       \
    const cudaError_t err__ = (call);                                                            \
    if (err__ != cudaSuccess) {                                                                  \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                    \
                     cudaGetErrorString(err__));                                                 \
        std::exit(1);                                                                            \
    }                                                                                            \
} while (0)

static void set_env_var(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) { setenv(k, v, 1); } else { unsetenv(k); }
#endif
}

// L2 scrub (>32 MiB writes to evict 6 MiB sm_86 L2 between timed launches).
static __global__ void k_flush_l2(uint4 * buf, size_t n_vec) {
    const size_t idx    = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_vec; i += stride) {
        buf[i] = make_uint4(0xdeadbeefu, (uint32_t) i, 0x12345678u, 0x9abcdef0u);
    }
}

// Stock-style scalar two-step reference (mirrors ggml_cuda_ar_add_kernel + separate ADD).
static __global__ void k_ref_ar_add_scalar(float * __restrict__ dst, const float * __restrict__ src, int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        dst[i] = ggml_cuda_ar_fadd_rn(dst[i], src[i]);
    }
}

static __global__ void k_ref_res_add_scalar(
        float * __restrict__ dst, const float * __restrict__ x, const float * __restrict__ p, int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        dst[i] = ggml_cuda_ar_fadd_rn(x[i], p[i]);
    }
}

// Vectorized float4 two-step reference (strict upper bound on unfused bandwidth).
static __global__ void __launch_bounds__(256) k_ref_add_v4(
        float * __restrict__ dst, const float * __restrict__ a, const float * __restrict__ b, int count) {
    const int tid       = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt        = gridDim.x * blockDim.x;
    const int count_vec = count / 4;
    const int tail      = count_vec * 4;
    const float4 * av   = reinterpret_cast<const float4 *>(a);
    const float4 * bv   = reinterpret_cast<const float4 *>(b);
    float4       * dv   = reinterpret_cast<float4 *>(dst);
    for (int i = tid; i < count_vec; i += nt) {
        const float4 va = av[i];
        const float4 vb = bv[i];
        float4 vo;
        vo.x = ggml_cuda_ar_fadd_rn(va.x, vb.x);
        vo.y = ggml_cuda_ar_fadd_rn(va.y, vb.y);
        vo.z = ggml_cuda_ar_fadd_rn(va.z, vb.z);
        vo.w = ggml_cuda_ar_fadd_rn(va.w, vb.w);
        dv[i] = vo;
    }
    if (tid < count - tail) {
        const int idx = tail + tid;
        dst[idx] = ggml_cuda_ar_fadd_rn(a[idx], b[idx]);
    }
}

static void fill_test_inputs(std::vector<float> & p0, std::vector<float> & p1, std::vector<float> & x, std::mt19937 & rng) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const size_t n = p0.size();
    for (size_t i = 0; i < n; ++i) {
        if (i % 17 == 0) {
            // Order-sensitive: fl(x + fl(p0 + p1)) = 16777218.0f != fl(fl(x + p0) + p1) = 16777216.0f.
            x[i] = 16777216.0f; p0[i] = 0.6f; p1[i] = 0.6f;
        } else if (i % 17 == 1) {
            // Card-asymmetry trap if reassociated: (x + p0) + p1 != (x + p1) + p0.
            x[i] = 16777216.0f; p0[i] = 1.0f; p1[i] = -0.6f;
        } else if (i % 17 == 2) {
            x[i] = -0.0f; p0[i] = 0.0f; p1[i] = -0.0f;
        } else if (i % 17 == 3) {
            // Subnormal check: IEEE-754 RN without FTZ (UNIT TU) -> 1.60000006e-38 (0x00ae397e);
            // sm_86 FTZ (ggml-cuda -use_fast_math, both unfused and fused) -> +0.0f (0x00000000).
            x[i] = 1.0e-38f; p0[i] = 3.0e-39f; p1[i] = 3.0e-39f;
        } else {
            x[i]  = dist(rng) * 4.0f;
            p0[i] = dist(rng);
            p1[i] = dist(rng);
        }
    }
}

static void compute_cpu_ref(const std::vector<float> & x, const std::vector<float> & p0,
                            const std::vector<float> & p1, std::vector<float> & out) {
    const size_t n = x.size();
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const volatile float s = p0[i] + p1[i];
        out[i] = x[i] + s;
    }
}

static inline float ftz_f32(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7f800000u) == 0u && (u & 0x007fffffu) != 0u) {
        u &= 0x80000000u;
        std::memcpy(&v, &u, 4);
    }
    return v;
}

// Matches sm_86 add.rn.ftz.f32: flush subnormal inputs and subnormal output to signed zero.
static inline float fadd_rn_ftz_cpu(float a, float b) {
    const volatile float fa = ftz_f32(a);
    const volatile float fb = ftz_f32(b);
    const float s = fa + fb;
    return ftz_f32(s);
}

static void compute_cpu_ref_ftz(const std::vector<float> & x, const std::vector<float> & p0,
                                const std::vector<float> & p1, std::vector<float> & out) {
    const size_t n = x.size();
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const float s = fadd_rn_ftz_cpu(p0[i], p1[i]);
        out[i] = fadd_rn_ftz_cpu(x[i], s);
    }
}

static bool bit_equal(const std::vector<float> & a, const std::vector<float> & b, const char * tag, int count) {
    if (a.size() != b.size()) {
        std::fprintf(stderr, "FAIL %s count=%d: size mismatch\n", tag, count);
        return false;
    }
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0) {
        return true;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            std::fprintf(stderr, "FAIL %s count=%d: first diff at %zu: got %.9g (0x%08x) vs ref %.9g (0x%08x)\n",
                         tag, count, i, a[i], ua, b[i], ub);
            break;
        }
    }
    return false;
}

static bool test_single_device_kernels(int nsm, std::mt19937 & rng) {
    const int sizes[] = {
        1, 3, 17, 255, 256, 1023,
        2304,        // 9,216 B (Inkling T=1)
        2304 * 3,    // T=3
        2304 * 7,    // T=7
        5120,        // 20,480 B (27B T=1)
        5120 * 5,    // T=5
        9216,        // 9,216 elems
        20480,       // 20,480 elems
        262143,      // 1 MB - 4 B (tail 3)
        262144,      // 1 MB
        262145,      // 1 MB + 4 B (tail 1)
        10485760,    // 41.94 MB (27B T=2048)
        10485763     // 41.94 MB + 12 B (unaligned tail above 32 MB)
    };

    const int max_n = 10485763;
    const size_t max_bytes = (size_t) max_n * sizeof(float);
    float * d_p0 = nullptr, * d_p1 = nullptr, * d_x = nullptr, * d_out = nullptr, * d_tmp = nullptr;
    CUDA_CK(cudaMalloc(&d_p0, max_bytes));
    CUDA_CK(cudaMalloc(&d_p1, max_bytes));
    CUDA_CK(cudaMalloc(&d_x, max_bytes));
    CUDA_CK(cudaMalloc(&d_out, max_bytes));
    CUDA_CK(cudaMalloc(&d_tmp, max_bytes));

    // Pinned mapped buffers for single-device chunked kernel verification (up to 1 MB).
    const size_t chunk_bytes = 1024u * 1024u;
    const size_t arr_bytes   = (size_t) GGML_CUDA_AR_FUSE_KERNEL_BLOCKS * GGML_CUDA_AR_FUSE_ARRIVAL_STRIDE;
    float * h_mine = nullptr, * h_other = nullptr, * d_mine = nullptr, * d_other = nullptr;
    int   * h_arr_mine = nullptr, * h_arr_other = nullptr, * d_arr_mine = nullptr, * d_arr_other = nullptr;
    CUDA_CK(cudaHostAlloc(&h_mine,      chunk_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
    CUDA_CK(cudaHostAlloc(&h_other,     chunk_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
    CUDA_CK(cudaHostAlloc(&h_arr_mine,  arr_bytes,   cudaHostAllocPortable | cudaHostAllocMapped));
    CUDA_CK(cudaHostAlloc(&h_arr_other, arr_bytes,   cudaHostAllocPortable | cudaHostAllocMapped));
    CUDA_CK(cudaHostGetDevicePointer(&d_mine,      h_mine,      0));
    CUDA_CK(cudaHostGetDevicePointer(&d_other,     h_other,     0));
    CUDA_CK(cudaHostGetDevicePointer(&d_arr_mine,  h_arr_mine,  0));
    CUDA_CK(cudaHostGetDevicePointer(&d_arr_other, h_arr_other, 0));

    bool ok = true;
    int token = 1;
    constexpr int ARRIVAL_INTS = (int) (GGML_CUDA_AR_FUSE_ARRIVAL_STRIDE / sizeof(int));

    for (const int count : sizes) {
        const size_t nbytes = (size_t) count * sizeof(float);
        std::vector<float> hp0(count), hp1(count), hx(count), hcpu, hgpu_ref(count), hgot(count), hswap(count);
        fill_test_inputs(hp0, hp1, hx, rng);
        compute_cpu_ref(hx, hp0, hp1, hcpu);

        CUDA_CK(cudaMemcpy(d_p0, hp0.data(), nbytes, cudaMemcpyHostToDevice));
        CUDA_CK(cudaMemcpy(d_p1, hp1.data(), nbytes, cudaMemcpyHostToDevice));
        CUDA_CK(cudaMemcpy(d_x,  hx.data(),  nbytes, cudaMemcpyHostToDevice));

        // 1) Two-step GPU reference.
        CUDA_CK(cudaMemcpy(d_tmp, d_p0, nbytes, cudaMemcpyDeviceToDevice));
        const int nb_ref = std::min((count + 255) / 256, 1024);
        k_ref_ar_add_scalar<<<nb_ref, 256>>>(d_tmp, d_p1, count);
        k_ref_res_add_scalar<<<nb_ref, 256>>>(d_out, d_x, d_tmp, count);
        CUDA_CK(cudaGetLastError());
        CUDA_CK(cudaMemcpy(hgpu_ref.data(), d_out, nbytes, cudaMemcpyDeviceToHost));
        ok &= bit_equal(hgpu_ref, hcpu, "two-step-ref-vs-cpu", count);

        // 2) Copy-engine fused kernel: disjoint, swapped (card symmetry), dst==p_own, dst==x.
        ggml_cuda_ar_launch_add_fuse(d_out, d_p0, d_p1, d_x, count, nsm, 0);
        CUDA_CK(cudaGetLastError());
        CUDA_CK(cudaMemcpy(hgot.data(), d_out, nbytes, cudaMemcpyDeviceToHost));
        ok &= bit_equal(hgot, hcpu, "add_fuse-disjoint", count);
        ok &= bit_equal(hgot, hgpu_ref, "add_fuse-vs-2step", count);

        ggml_cuda_ar_launch_add_fuse(d_out, d_p1, d_p0, d_x, count, nsm, 0);
        CUDA_CK(cudaGetLastError());
        CUDA_CK(cudaMemcpy(hswap.data(), d_out, nbytes, cudaMemcpyDeviceToHost));
        ok &= bit_equal(hswap, hgot, "add_fuse-symmetry", count);

        // Aliasing: dst == p_own.
        CUDA_CK(cudaMemcpy(d_tmp, d_p0, nbytes, cudaMemcpyDeviceToDevice));
        ggml_cuda_ar_launch_add_fuse(d_tmp, d_tmp, d_p1, d_x, count, nsm, 0);
        CUDA_CK(cudaGetLastError());
        CUDA_CK(cudaMemcpy(hgot.data(), d_tmp, nbytes, cudaMemcpyDeviceToHost));
        ok &= bit_equal(hgot, hcpu, "add_fuse-alias-P", count);

        // Aliasing: dst == x.
        CUDA_CK(cudaMemcpy(d_tmp, d_x, nbytes, cudaMemcpyDeviceToDevice));
        ggml_cuda_ar_launch_add_fuse(d_tmp, d_p0, d_p1, d_tmp, count, nsm, 0);
        CUDA_CK(cudaGetLastError());
        CUDA_CK(cudaMemcpy(hgot.data(), d_tmp, nbytes, cudaMemcpyDeviceToHost));
        ok &= bit_equal(hgot, hcpu, "add_fuse-alias-X", count);

        // 3) Chunked kernel (sizes <= 1 MB): disjoint, symmetry, dst==p_own, dst==x, plus host_mine & arrival check.
        if (nbytes <= chunk_bytes) {
            auto run_chunk = [&](const float * dp_own, const float * dx_in, float * ddst,
                                 const std::vector<float> & peer_host, const char * tag) {
                std::memcpy(h_other, peer_host.data(), nbytes);
                std::memset(h_mine, 0, nbytes);
                std::memset(h_arr_mine, 0, arr_bytes);
                for (int b = 0; b < GGML_CUDA_AR_FUSE_KERNEL_BLOCKS; ++b) {
                    h_arr_other[b * ARRIVAL_INTS] = token;
                }
                ggml_cuda_ar_launch_chunk_fuse_add(
                    dp_own, dx_in, ddst, d_mine, d_other, count, d_arr_mine, d_arr_other, token, 0);
                CUDA_CK(cudaGetLastError());
                CUDA_CK(cudaDeviceSynchronize());
                ++token;

                CUDA_CK(cudaMemcpy(hgot.data(), ddst, nbytes, cudaMemcpyDeviceToHost));
                ok &= bit_equal(hgot, hcpu, tag, count);
                for (int b = 0; b < GGML_CUDA_AR_FUSE_KERNEL_BLOCKS; ++b) {
                    if (h_arr_mine[b * ARRIVAL_INTS] != token - 1) {
                        std::fprintf(stderr, "FAIL %s count=%d: arrival slot %d mismatch\n", tag, count, b);
                        ok = false;
                        break;
                    }
                }
            };

            run_chunk(d_p0, d_x, d_out, hp1, "chunk_fuse-disjoint");
            std::vector<float> hmine_vec(h_mine, h_mine + count);
            ok &= bit_equal(hmine_vec, hp0, "chunk_fuse-host_mine", count);

            run_chunk(d_p1, d_x, d_out, hp0, "chunk_fuse-symmetry");

            CUDA_CK(cudaMemcpy(d_tmp, d_p0, nbytes, cudaMemcpyDeviceToDevice));
            run_chunk(d_tmp, d_x, d_tmp, hp1, "chunk_fuse-alias-P");

            CUDA_CK(cudaMemcpy(d_tmp, d_x, nbytes, cudaMemcpyDeviceToDevice));
            run_chunk(d_p0, d_tmp, d_tmp, hp1, "chunk_fuse-alias-X");
        }
    }

    CUDA_CK(cudaFreeHost(h_mine));
    CUDA_CK(cudaFreeHost(h_other));
    CUDA_CK(cudaFreeHost(h_arr_mine));
    CUDA_CK(cudaFreeHost(h_arr_other));
    CUDA_CK(cudaFree(d_p0));
    CUDA_CK(cudaFree(d_p1));
    CUDA_CK(cudaFree(d_x));
    CUDA_CK(cudaFree(d_out));
    CUDA_CK(cudaFree(d_tmp));

    std::printf("[UNIT] single-device fused add + chunked kernels (18 sizes, symmetry, aliasing): %s\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

template <typename FN>
static double measure_median_us(FN && fn, uint4 * d_flush, size_t flush_vecs, int warmup = 5, int iters = 25) {
    for (int i = 0; i < warmup; ++i) { fn(); }
    CUDA_CK(cudaDeviceSynchronize());

    std::vector<double> times;
    times.reserve(iters);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CK(cudaEventCreate(&ev0));
    CUDA_CK(cudaEventCreate(&ev1));
    for (int i = 0; i < iters; ++i) {
        k_flush_l2<<<256, 256>>>(d_flush, flush_vecs);
        CUDA_CK(cudaEventRecord(ev0));
        fn();
        CUDA_CK(cudaEventRecord(ev1));
        CUDA_CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CK(cudaEventElapsedTime(&ms, ev0, ev1));
        times.push_back((double) ms * 1000.0);
    }
    CUDA_CK(cudaEventDestroy(ev0));
    CUDA_CK(cudaEventDestroy(ev1));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

static bool run_microbench(int nsm, bool check_bar) {
    const size_t flush_bytes = 32u * 1024u * 1024u;
    const size_t flush_vecs  = flush_bytes / sizeof(uint4);
    uint4 * d_flush = nullptr;
    CUDA_CK(cudaMalloc(&d_flush, flush_bytes));

    struct Shape { const char * name; int count; };
    const Shape shapes[] = {
        { "Inkling T=2048 [2304,2048]", 2304 * 2048 },
        { "27B     T=2048 [5120,2048]", 5120 * 2048 },
    };

    bool bar_ok = true;
    for (const Shape & s : shapes) {
        const size_t nbytes = (size_t) s.count * sizeof(float);
        float * d_p0 = nullptr, * d_p1 = nullptr, * d_x = nullptr, * d_r = nullptr, * d_ptmp = nullptr;
        CUDA_CK(cudaMalloc(&d_p0, nbytes));
        CUDA_CK(cudaMalloc(&d_p1, nbytes));
        CUDA_CK(cudaMalloc(&d_x,  nbytes));
        CUDA_CK(cudaMalloc(&d_r,  nbytes));
        CUDA_CK(cudaMalloc(&d_ptmp, nbytes));
        CUDA_CK(cudaMemset(d_p0, 0x3c, nbytes));
        CUDA_CK(cudaMemset(d_p1, 0x3c, nbytes));
        CUDA_CK(cudaMemset(d_x,  0x3c, nbytes));
        CUDA_CK(cudaMemset(d_ptmp, 0x3c, nbytes));

        const int nb_sc = std::min((s.count + 255) / 256, 1024);
        const int nb_v4 = std::max(1, std::min(((s.count / 4) + 255) / 256, nsm > 0 ? nsm * 12 : 1024));

        const double us_scalar_2step = measure_median_us([&]() {
            k_ref_ar_add_scalar<<<nb_sc, 256>>>(d_ptmp, d_p1, s.count);
            k_ref_res_add_scalar<<<nb_sc, 256>>>(d_r, d_x, d_ptmp, s.count);
        }, d_flush, flush_vecs);

        const double us_vec4_2step = measure_median_us([&]() {
            k_ref_add_v4<<<nb_v4, 256>>>(d_ptmp, d_p0, d_p1, s.count);
            k_ref_add_v4<<<nb_v4, 256>>>(d_r, d_x, d_ptmp, s.count);
        }, d_flush, flush_vecs);

        const double us_fused = measure_median_us([&]() {
            ggml_cuda_ar_launch_add_fuse(d_r, d_p0, d_p1, d_x, s.count, nsm, 0);
        }, d_flush, flush_vecs);

        // Spec byte formula: bytes = X + 2 P + R = 4 * tensor_bytes.
        const double algo_bytes   = 4.0 * (double) nbytes;
        const double gbps_scalar  = algo_bytes / (us_scalar_2step * 1e3);
        const double gbps_vec4    = algo_bytes / (us_vec4_2step * 1e3);
        const double gbps_fused   = algo_bytes / (us_fused * 1e3);
        const double ratio_scalar = gbps_fused / gbps_scalar;
        const double ratio_vec4   = gbps_fused / gbps_vec4;

        std::printf("[BENCH L2-FLUSH] %-27s (bytes=%.2f MB) | "
                    "2step-scalar=%6.1f us (%5.1f GB/s) | 2step-v4=%6.1f us (%5.1f GB/s) | "
                    "fused=%6.1f us (%5.1f GB/s, %.1f%% of 936) | xScalar=%.2fx xV4=%.2fx | BAR(>=1.30x)=%s\n",
                    s.name, algo_bytes / 1e6,
                    us_scalar_2step, gbps_scalar,
                    us_vec4_2step, gbps_vec4,
                    us_fused, gbps_fused, 100.0 * gbps_fused / 936.0,
                    ratio_scalar, ratio_vec4,
                    ratio_scalar >= 1.30 ? "PASS" : "FAIL");
        if (check_bar && s.count == 5120 * 2048 && ratio_scalar < 1.30) {
            bar_ok = false;
        }

        CUDA_CK(cudaFree(d_p0));
        CUDA_CK(cudaFree(d_p1));
        CUDA_CK(cudaFree(d_x));
        CUDA_CK(cudaFree(d_r));
        CUDA_CK(cudaFree(d_ptmp));
    }

    CUDA_CK(cudaFree(d_flush));
    return bar_ok;
}

// Unfused library reference: stock comm_allreduce followed by stock GGML_OP_ADD on both GPUs.
static bool run_unfused_2gpu_ref(
        ggml_backend_comm_allreduce_tensor_t comm_ar,
        void * comm_ctx,
        ggml_backend_t be[2],
        const std::vector<float> & hp0,
        const std::vector<float> & hp1,
        const std::vector<float> & hx,
        std::vector<float> & ref0,
        std::vector<float> & ref1) {
    const int count = (int) hp0.size();
    const size_t nbytes = (size_t) count * sizeof(float);
    ggml_context * ctx[2] = {};
    ggml_backend_buffer_t buf[2] = {};
    ggml_tensor * p[2] = {}, * x[2] = {}, * add_out[2] = {};
    ggml_cgraph * gf[2] = {};

    bool alloc_ok = true;
    for (int d = 0; d < 2; ++d) {
        ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ctx[d] = ggml_init(ip);
        if (!ctx[d]) {
            alloc_ok = false;
            break;
        }
        p[d]       = ggml_new_tensor_1d(ctx[d], GGML_TYPE_F32, count);
        x[d]       = ggml_new_tensor_1d(ctx[d], GGML_TYPE_F32, count);
        add_out[d] = ggml_add(ctx[d], x[d], p[d]);
        gf[d]      = ggml_new_graph(ctx[d]);
        ggml_build_forward_expand(gf[d], add_out[d]);
        p[d]->flags |= GGML_TENSOR_FLAG_COMPUTE;
        buf[d] = ggml_backend_alloc_ctx_tensors(ctx[d], be[d]);
        if (!buf[d]) {
            alloc_ok = false;
            break;
        }
    }

    bool ok = alloc_ok;
    if (ok) {
        ggml_backend_tensor_set(p[0], hp0.data(), 0, nbytes);
        ggml_backend_tensor_set(p[1], hp1.data(), 0, nbytes);
        ggml_backend_tensor_set(x[0], hx.data(),  0, nbytes);
        ggml_backend_tensor_set(x[1], hx.data(),  0, nbytes);
        ggml_backend_synchronize(be[0]);
        ggml_backend_synchronize(be[1]);

        ok = comm_ar(comm_ctx, p);
        if (ok) {
            ggml_backend_synchronize(be[0]);
            ggml_backend_synchronize(be[1]);
            for (int d = 0; d < 2; ++d) {
                if (ggml_backend_graph_compute(be[d], gf[d]) != GGML_STATUS_SUCCESS) {
                    ok = false;
                }
            }
            ggml_backend_synchronize(be[0]);
            ggml_backend_synchronize(be[1]);
            if (ok) {
                ref0.resize(count);
                ref1.resize(count);
                ggml_backend_tensor_get(add_out[0], ref0.data(), 0, nbytes);
                ggml_backend_tensor_get(add_out[1], ref1.data(), 0, nbytes);
            }
        }
    }

    for (int d = 0; d < 2; ++d) {
        if (buf[d]) { ggml_backend_buffer_free(buf[d]); }
        if (ctx[d]) { ggml_free(ctx[d]); }
    }
    return ok;
}

static bool test_comm_api_and_guards(int n_dev, std::mt19937 & rng) {
    ggml_backend_reg_t reg = ggml_backend_cuda_reg();
    auto comm_init = (ggml_backend_comm_init_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_init");
    auto comm_free = (ggml_backend_comm_free_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_free");
    auto comm_ar   = (ggml_backend_comm_allreduce_tensor_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_tensor");
    auto comm_add  = (ggml_backend_comm_allreduce_add_tensor_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_add_tensor");

    if (!comm_init || !comm_free || !comm_ar || !comm_add) {
        std::fprintf(stderr, "FAIL: comm proc addresses missing\n");
        return false;
    }

    // Null comm_ctx must decline cleanly.
    if (comm_add(nullptr, nullptr, nullptr, nullptr)) {
        std::fprintf(stderr, "FAIL: comm_add(nullptr) returned true\n");
        return false;
    }

    if (n_dev < 2) {
        std::printf("[COMM] 1 CUDA device present: proc registration + null guard PASS (2-GPU live test skipped)\n");
        return true;
    }

    ggml_backend_t be[2] = { ggml_backend_cuda_init(0), ggml_backend_cuda_init(1) };
    if (!be[0] || !be[1]) {
        std::fprintf(stderr, "FAIL: ggml_backend_cuda_init failed\n");
        return false;
    }

    bool ok = true;

    // Helper: allocate matching tensors on both GPUs and run a single 2-GPU test case.
    auto check_2gpu_size = [&](void * comm_ctx, int count, int alias_mode, bool expect_ok, const char * tag) {
        const size_t nbytes = (size_t) count * sizeof(float);
        ggml_context * ctx[2] = {};
        ggml_backend_buffer_t buf[2] = {};
        ggml_tensor * p[2] = {}, * x[2] = {}, * r[2] = {};
        for (int d = 0; d < 2; ++d) {
            ggml_init_params ip = { 16 * ggml_tensor_overhead(), nullptr, true };
            ctx[d] = ggml_init(ip);
            p[d] = ggml_new_tensor_1d(ctx[d], GGML_TYPE_F32, count);
            x[d] = ggml_new_tensor_1d(ctx[d], GGML_TYPE_F32, count);
            r[d] = ggml_new_tensor_1d(ctx[d], GGML_TYPE_F32, count);
            p[d]->flags |= GGML_TENSOR_FLAG_COMPUTE;
            buf[d] = ggml_backend_alloc_ctx_tensors(ctx[d], be[d]);
        }

        std::vector<float> hp0(count), hp1(count), hx(count);
        fill_test_inputs(hp0, hp1, hx, rng);

        ggml_backend_tensor_set(p[0], hp0.data(), 0, nbytes);
        ggml_backend_tensor_set(p[1], hp1.data(), 0, nbytes);
        ggml_backend_tensor_set(x[0], hx.data(),  0, nbytes);
        ggml_backend_tensor_set(x[1], hx.data(),  0, nbytes);
        ggml_backend_synchronize(be[0]);
        ggml_backend_synchronize(be[1]);

        ggml_tensor * dsts[2] = {
            alias_mode == 1 ? p[0] : (alias_mode == 2 ? x[0] : r[0]),
            alias_mode == 1 ? p[1] : (alias_mode == 2 ? x[1] : r[1]),
        };

        const bool got = comm_add(comm_ctx, p, x, dsts);
        std::vector<float> out0, out1;
        if (got != expect_ok) {
            std::fprintf(stderr, "FAIL %s: expected %d got %d\n", tag, (int) expect_ok, (int) got);
            ok = false;
        } else if (got) {
            ggml_backend_synchronize(be[0]);
            ggml_backend_synchronize(be[1]);
            out0.resize(count);
            out1.resize(count);
            ggml_backend_tensor_get(dsts[0], out0.data(), 0, nbytes);
            ggml_backend_tensor_get(dsts[1], out1.data(), 0, nbytes);
        }

        for (int d = 0; d < 2; ++d) {
            ggml_backend_buffer_free(buf[d]);
            ggml_free(ctx[d]);
        }

        if (got && got == expect_ok) {
            // Library ggml-cuda compiles with -use_fast_math (FTZ): verify bit-exact parity
            // against both the live unfused library path (comm_allreduce + stock GGML_OP_ADD)
            // and an sm_86 FTZ CPU reference. Index 3 (subnormal) must flush to +0.0f (0x00000000).
            std::vector<float> hcpu_ftz, ref0, ref1;
            compute_cpu_ref_ftz(hx, hp0, hp1, hcpu_ftz);

            if (count > 3) {
                uint32_t u3 = 0;
                std::memcpy(&u3, &hcpu_ftz[3], 4);
                if (u3 != 0x00000000u) {
                    std::fprintf(stderr, "FAIL %s count=%d: FTZ subnormal ref at 3 is 0x%08x, expected 0x00000000\n",
                                 tag, count, u3);
                    ok = false;
                }
            }

            if (!run_unfused_2gpu_ref(comm_ar, comm_ctx, be, hp0, hp1, hx, ref0, ref1)) {
                std::fprintf(stderr, "FAIL %s count=%d: unfused 2-GPU library reference failed\n", tag, count);
                ok = false;
            } else {
                char subtag[128];
                std::snprintf(subtag, sizeof(subtag), "%s-unfused-vs-ftz-c0", tag);
                ok &= bit_equal(ref0, hcpu_ftz, subtag, count);
                std::snprintf(subtag, sizeof(subtag), "%s-unfused-vs-ftz-c1", tag);
                ok &= bit_equal(ref1, hcpu_ftz, subtag, count);
                std::snprintf(subtag, sizeof(subtag), "%s-fused-vs-unfused-c0", tag);
                ok &= bit_equal(out0, ref0, subtag, count);
                std::snprintf(subtag, sizeof(subtag), "%s-fused-vs-unfused-c1", tag);
                ok &= bit_equal(out1, ref1, subtag, count);
            }
            ok &= bit_equal(out0, out1, "2gpu-card0-vs-card1", count);
        }
    };

    // (a) Default OFF: GGML_CUDA_AR_FUSE_ADD unset must decline.
    set_env_var("GGML_CUDA_ALLREDUCE", "internal");
    set_env_var("GGML_CUDA_AR_FUSE_ADD", nullptr);
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "0");
    {
        void * cc = comm_init(be, 2);
        if (!cc) { std::fprintf(stderr, "FAIL: comm_init (env-off) returned null\n"); ok = false; }
        else { check_2gpu_size(cc, 2304, 0, false, "2gpu-env-off"); comm_free(cc); }
    }

    // (b) Butterfly mode (GGML_CUDA_ALLREDUCE=none) must decline even with fuse env on.
    set_env_var("GGML_CUDA_ALLREDUCE", "none");
    set_env_var("GGML_CUDA_AR_FUSE_ADD", "1");
    {
        void * cc = comm_init(be, 2);
        if (!cc) { std::fprintf(stderr, "FAIL: comm_init (butterfly) returned null\n"); ok = false; }
        else { check_2gpu_size(cc, 2304, 0, false, "2gpu-butterfly-decline"); comm_free(cc); }
    }

    // (c) BF16 wire threshold active must decline.
    set_env_var("GGML_CUDA_ALLREDUCE", "internal");
    set_env_var("GGML_CUDA_AR_FUSE_ADD", "1");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "1");
    set_env_var("GGML_CUDA_AR_Q8", "0");
    set_env_var("GGML_CUDA_AR_P2P", "0");
    {
        void * cc = comm_init(be, 2);
        if (!cc) { std::fprintf(stderr, "FAIL: comm_init (bf16) returned null\n"); ok = false; }
        else { check_2gpu_size(cc, 2304, 0, false, "2gpu-bf16-wire-decline"); comm_free(cc); }
    }

    // (c2) Default Q8 wire on large (>= 1 MiB) tensors must decline fuse_add cleanly.
    set_env_var("GGML_CUDA_ALLREDUCE", "internal");
    set_env_var("GGML_CUDA_AR_FUSE_ADD", "1");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "0");
    set_env_var("GGML_CUDA_AR_Q8", "1");
    set_env_var("GGML_CUDA_AR_P2P", "0");
    {
        void * cc = comm_init(be, 2);
        if (!cc) { std::fprintf(stderr, "FAIL: comm_init (q8-decline) returned null\n"); ok = false; }
        else { check_2gpu_size(cc, 10485760, 1, false, "2gpu-q8-wire-decline"); comm_free(cc); }
    }

    // (d) Live 2-GPU internal + GGML_CUDA_AR_FUSE_ADD=1 (FP32 wire, Q8/P2P disabled).
    set_env_var("GGML_CUDA_ALLREDUCE", "internal");
    set_env_var("GGML_CUDA_AR_FUSE_ADD", "1");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "0");
    set_env_var("GGML_CUDA_AR_Q8", "0");
    set_env_var("GGML_CUDA_AR_P2P", "0");
    {
        void * cc = comm_init(be, 2);
        if (!cc) {
            std::fprintf(stderr, "FAIL: comm_init (fuse_add) returned null\n");
            ok = false;
        } else {
        check_2gpu_size(cc, 2304,     0, true, "2gpu-chunk-9.2KB-disjoint");
        check_2gpu_size(cc, 5120,     1, true, "2gpu-chunk-20.5KB-aliasP");
        check_2gpu_size(cc, 262143,   2, true, "2gpu-chunk-1MB-4-aliasX");
        check_2gpu_size(cc, 262144,   0, true, "2gpu-copy-1MB-disjoint");
        check_2gpu_size(cc, 10485760, 1, true, "2gpu-copy-41.9MB-outer-aliasP");

        // Guard-parity negative cases on live 2-GPU pipeline.
        ggml_context * ctx[2] = {};
        ggml_backend_buffer_t buf[2] = {};
        ggml_tensor * p[2] = {}, * x[2] = {}, * r[2] = {}, * f16[2] = {}, * mis[2] = {}, * big[2] = {}, * nc[2] = {};
        for (int d = 0; d < 2; ++d) {
            ggml_init_params ip = { 32 * ggml_tensor_overhead(), nullptr, true };
            ctx[d] = ggml_init(ip);
            p[d]   = ggml_new_tensor_1d(ctx[d], GGML_TYPE_F32, 256);
            x[d]   = ggml_new_tensor_1d(ctx[d], GGML_TYPE_F32, 256);
            r[d]   = ggml_new_tensor_1d(ctx[d], GGML_TYPE_F32, 256);
            f16[d] = ggml_new_tensor_1d(ctx[d], GGML_TYPE_F16, 256);
            mis[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, 128, 2);
            big[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, 128, 4);
            nc[d]  = ggml_view_2d(ctx[d], big[d], 64, 4, 128 * sizeof(float), 0);
            p[d]->flags |= GGML_TENSOR_FLAG_COMPUTE;
            f16[d]->flags |= GGML_TENSOR_FLAG_COMPUTE;
            nc[d]->flags |= GGML_TENSOR_FLAG_COMPUTE;
            buf[d] = ggml_backend_alloc_ctx_tensors(ctx[d], be[d]);
        }

        auto expect_decline = [&](ggml_tensor ** pp, ggml_tensor ** xx, ggml_tensor ** rr, const char * tag) {
            if (comm_add(cc, pp, xx, rr)) {
                std::fprintf(stderr, "FAIL guard %s: unexpectedly accepted\n", tag);
                ok = false;
            }
        };

        expect_decline(f16, x, r, "type-f16");
        expect_decline(p, mis, r, "shape-mismatch");
        expect_decline(nc, x, r, "non-contiguous");
        expect_decline(p, p, r, "alias-X-eq-P");

        p[1]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
        expect_decline(p, x, r, "inactive-shard");
        p[1]->flags |= GGML_TENSOR_FLAG_COMPUTE;

        ggml_tensor unaligned = *p[0];
        unaligned.data = static_cast<char *>(p[0]->data) + 4;
        ggml_tensor * p_unaligned[2] = { &unaligned, p[1] };
        expect_decline(p_unaligned, x, r, "unaligned-ptr");

        ggml_tensor overlap = *r[0];
        overlap.data = static_cast<char *>(p[0]->data) + 16;
        ggml_tensor * r_overlap[2] = { &overlap, r[1] };
        expect_decline(p, x, r_overlap, "partial-overlap");

        for (int d = 0; d < 2; ++d) {
            ggml_backend_buffer_free(buf[d]);
            ggml_free(ctx[d]);
        }
        comm_free(cc);
        }
    }

    set_env_var("GGML_CUDA_ALLREDUCE", nullptr);
    set_env_var("GGML_CUDA_AR_FUSE_ADD", nullptr);
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_Q8", nullptr);
    set_env_var("GGML_CUDA_AR_P2P", nullptr);
    ggml_backend_free(be[0]);
    ggml_backend_free(be[1]);

    std::printf("[COMM] 2-GPU live pipeline + guard parity: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char ** argv) {
    bool check_bar = false;
    bool skip_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--check-bar") == 0) { check_bar = true; }
        else if (std::strcmp(argv[i], "--no-bench") == 0) { skip_bench = true; }
    }

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::fprintf(stderr, "SKIP: no CUDA GPU available\n");
        return 77;
    }

    CUDA_CK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA_CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (SM %d.%d, %d SMs, L2 %.1f MiB), total GPUs=%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize / (1024.0 * 1024.0), n_dev);

    std::mt19937 rng(20261125);
    bool ok = true;
    ok &= test_single_device_kernels(prop.multiProcessorCount, rng);
    ok &= test_comm_api_and_guards(n_dev, rng);
    if (!skip_bench) {
        ok &= run_microbench(prop.multiProcessorCount, check_bar);
    }
    return ok ? 0 : 1;
}
