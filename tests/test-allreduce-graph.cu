// 2-GPU AllReduce microbench and correctness gate for GGML_CUDA_AR_LOCKSTEP.
// Exercises mapped pinned host memory (no P2P required) across three arms:
//   A: stock ggml_cuda_ar_allreduce (8 blocks, 2-slot pool + host cudaEventSynchronize)
//   B: lockstep non-blocking lean kernel (3-slot ring, device counter, eager)
//   C: Arm B captured into one whole-chain CUDA graph per card (2 cudaGraphLaunch)
//
// Tests 120 x 20 KiB and 112 x 80 KiB FP32, odd AR counts (3, 113), bit-exactness
// vs Arm A across many un-synced back-to-back replays, injected ~500 us random skew
// on both GPU0 and GPU1, zero-sync eager <-> graph mixing, F32->BF16 / F16 / BF16
// wire types, stock multi-chunk wraparound regression, and (T5) GGML_CUDA_AR_TAGGED=1 tagged words vs stock BF16 wire.
// Exits 77 when fewer than 2 CUDA GPUs are present; exits non-zero on any bitdiff or hang.

#include "allreduce.cuh"
#include "allreduce-tag3.cuh"
#include "allreduce-l2pf.cuh"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CUDA_CK(call) do {                                                                 \
    const cudaError_t err_ = (call);                                                       \
    if (err_ != cudaSuccess) {                                                             \
        std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n",                             \
                     __FILE__, __LINE__, #call, cudaGetErrorString(err_));                 \
        std::_Exit(1);                                                                     \
    }                                                                                      \
} while (0)

static void set_env_var(const char * name, const char * val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static void sync_both(cudaStream_t streams[2]) {
    CUDA_CK(cudaSetDevice(0));
    CUDA_CK(cudaStreamSynchronize(streams[0]));
    CUDA_CK(cudaSetDevice(1));
    CUDA_CK(cudaStreamSynchronize(streams[1]));
}

// Busy-wait kernel to inject controlled inter-GPU arrival skew inside both
// eager chains and captured CUDA graphs.
static __global__ void k_skew_delay(uint64_t delay_cycles, uint64_t * sink) {
    const uint64_t t0 = clock64();
    while ((uint64_t) (clock64() - t0) < delay_cycles) {
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *sink = clock64() - t0;
    }
}

struct HangWatchdog {
    std::atomic<bool>    stop{false};
    std::atomic<bool>    armed{false};
    std::atomic<int64_t> deadline_ms{0};
    std::mutex           mtx;
    std::string          arm;
    std::string          payload;
    int                  n_ar = 0;
    int                  timeout_s = 60;
    std::thread          worker;

    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    explicit HangWatchdog(int timeout_sec) : timeout_s(timeout_sec) {
        worker = std::thread([this]() {
            while (!stop.load(std::memory_order_relaxed)) {
                if (armed.load(std::memory_order_acquire) &&
                        now_ms() > deadline_ms.load(std::memory_order_relaxed)) {
                    std::lock_guard<std::mutex> lk(mtx);
                    std::printf("ARBENCH %s %s n %d total_us 0.00 per_ar_us 0.00 bitdiff 0 hangs 1\n",
                                arm.c_str(), payload.c_str(), n_ar);
                    std::fflush(stdout);
                    std::fprintf(stderr, "HANG DETECTED (>%ds) in arm=%s payload=%s n=%d\n",
                                 timeout_s, arm.c_str(), payload.c_str(), n_ar);
                    std::fflush(stderr);
                    std::_Exit(2);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        });
    }

    void begin(const char * arm_name, const char * payload_name, int count) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            arm     = arm_name;
            payload = payload_name;
            n_ar    = count;
        }
        deadline_ms.store(now_ms() + (int64_t) timeout_s * 1000, std::memory_order_relaxed);
        armed.store(true, std::memory_order_release);
    }

    void end() {
        armed.store(false, std::memory_order_release);
    }

    ~HangWatchdog() {
        armed.store(false, std::memory_order_relaxed);
        stop.store(true, std::memory_order_relaxed);
        if (worker.joinable()) {
            worker.join();
        }
    }
};

struct ChainBuffers {
    int                   n_ar  = 0;
    int                   count = 0;
    ggml_type             type  = GGML_TYPE_F32;
    size_t                elem_bytes = sizeof(float);
    ggml_context        * ctx[2] = {};
    ggml_backend_buffer_t buf[2] = {};
    std::vector<ggml_tensor *> t[2];
    uint8_t             * d_init[2] = {};
    std::vector<uint8_t>  h_init[2];

    ChainBuffers(ggml_backend_t be[2], int n_ar_, int count_, ggml_type type_ = GGML_TYPE_F32)
        : n_ar(n_ar_), count(count_), type(type_), elem_bytes(ggml_type_size(type_)) {
        const size_t total_bytes = (size_t) n_ar * (size_t) count * elem_bytes;
        for (int d = 0; d < 2; ++d) {
            h_init[d].resize(total_bytes);
            t[d].resize(n_ar, nullptr);
            ggml_init_params ip = { (size_t) (n_ar + 8) * ggml_tensor_overhead(), nullptr, true };
            ctx[d] = ggml_init(ip);
            if (!ctx[d]) {
                std::fprintf(stderr, "ggml_init failed on dev %d\n", d);
                std::_Exit(1);
            }
            for (int k = 0; k < n_ar; ++k) {
                t[d][k] = ggml_new_tensor_1d(ctx[d], type, count);
                t[d][k]->flags |= GGML_TENSOR_FLAG_COMPUTE;
            }
            buf[d] = ggml_backend_alloc_ctx_tensors(ctx[d], be[d]);
            if (!buf[d]) {
                std::fprintf(stderr, "ggml_backend_alloc_ctx_tensors failed on dev %d\n", d);
                std::_Exit(1);
            }
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaMalloc(&d_init[d], total_bytes));
        }
    }

    ~ChainBuffers() {
        for (int d = 0; d < 2; ++d) {
            if (d_init[d]) {
                CUDA_CK(cudaSetDevice(d));
                CUDA_CK(cudaFree(d_init[d]));
            }
            if (buf[d]) {
                ggml_backend_buffer_free(buf[d]);
            }
            if (ctx[d]) {
                ggml_free(ctx[d]);
            }
        }
    }

    float * h_init_f32(int d) {
        return reinterpret_cast<float *>(h_init[d].data());
    }

    // Async H2D on the backend compute streams (non-blocking) followed by sync so
    // subsequent D2D resets on streams[d] never race against stream-0 DMA.
    void upload_init(cudaStream_t streams[2]) {
        const size_t total_bytes = (size_t) n_ar * (size_t) count * elem_bytes;
        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaMemcpyAsync(d_init[d], h_init[d].data(), total_bytes,
                                    cudaMemcpyHostToDevice, streams[d]));
        }
        sync_both(streams);
    }

    void reset_work(cudaStream_t streams[2]) {
        const size_t tensor_bytes = (size_t) count * elem_bytes;
        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            for (int k = 0; k < n_ar; ++k) {
                CUDA_CK(cudaMemcpyAsync(
                    t[d][k]->data,
                    d_init[d] + (size_t) k * tensor_bytes,
                    tensor_bytes,
                    cudaMemcpyDeviceToDevice,
                    streams[d]));
            }
        }
    }

    void download_work_bytes(std::vector<uint8_t> out[2], cudaStream_t streams[2]) {
        const size_t tensor_bytes = (size_t) count * elem_bytes;
        const size_t total_bytes  = (size_t) n_ar * tensor_bytes;
        for (int d = 0; d < 2; ++d) {
            out[d].resize(total_bytes);
            CUDA_CK(cudaSetDevice(d));
            for (int k = 0; k < n_ar; ++k) {
                CUDA_CK(cudaMemcpyAsync(
                    out[d].data() + (size_t) k * tensor_bytes,
                    t[d][k]->data,
                    tensor_bytes,
                    cudaMemcpyDeviceToHost,
                    streams[d]));
            }
        }
        sync_both(streams);
    }

    void download_work(std::vector<float> out[2], cudaStream_t streams[2]) {
        const size_t total_elems  = (size_t) n_ar * (size_t) count;
        const size_t tensor_bytes = (size_t) count * sizeof(float);
        for (int d = 0; d < 2; ++d) {
            out[d].resize(total_elems);
            CUDA_CK(cudaSetDevice(d));
            for (int k = 0; k < n_ar; ++k) {
                CUDA_CK(cudaMemcpyAsync(
                    out[d].data() + (size_t) k * (size_t) count,
                    t[d][k]->data,
                    tensor_bytes,
                    cudaMemcpyDeviceToHost,
                    streams[d]));
            }
        }
        sync_both(streams);
    }
};

static void fill_full_range(ChainBuffers & cb, cudaStream_t streams[2], uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    const size_t total = (size_t) cb.n_ar * (size_t) cb.count;
    float * h0 = cb.h_init_f32(0);
    float * h1 = cb.h_init_f32(1);
    for (size_t i = 0; i < total; ++i) {
        if (i % 31 == 0) {
            h0[i] = 16777216.0f;
            h1[i] = 0.75f;
        } else if (i % 31 == 1) {
            h0[i] = -0.0f;
            h1[i] = -0.0f;
        } else if (i % 31 == 2) {
            h0[i] = 1.0e-38f;
            h1[i] = 3.0e-39f;
        } else {
            h0[i] = dist(rng);
            h1[i] = dist(rng);
        }
    }
    cb.upload_init(streams);
}

// Same-sign normal FP32 values scaled by 2^-80 so 80 consecutive in-place AR
// doublings stay strictly normal (no cancellation, no FTZ, no overflow) and
// match ldexpf(step0, 79) bit-for-bit.
static void fill_stress_batch(ChainBuffers & cb, cudaStream_t streams[2], uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> mag(0.5f, 1.25f);
    const size_t total = (size_t) cb.n_ar * (size_t) cb.count;
    float * h0 = cb.h_init_f32(0);
    float * h1 = cb.h_init_f32(1);
    for (size_t i = 0; i < total; ++i) {
        const float sgn = (rng() & 1u) ? 1.0f : -1.0f;
        h0[i] = std::ldexp(sgn * mag(rng), -80);
        h1[i] = std::ldexp(sgn * mag(rng), -80);
    }
    cb.upload_init(streams);
}

static void fill_typed_batch(ChainBuffers & cb, cudaStream_t streams[2], uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const size_t total = (size_t) cb.n_ar * (size_t) cb.count;
    if (cb.type == GGML_TYPE_F32) {
        float * h0 = cb.h_init_f32(0);
        float * h1 = cb.h_init_f32(1);
        for (size_t i = 0; i < total; ++i) {
            h0[i] = dist(rng);
            h1[i] = dist(rng);
        }
    } else if (cb.type == GGML_TYPE_F16) {
        auto * h0 = reinterpret_cast<ggml_fp16_t *>(cb.h_init[0].data());
        auto * h1 = reinterpret_cast<ggml_fp16_t *>(cb.h_init[1].data());
        for (size_t i = 0; i < total; ++i) {
            h0[i] = ggml_fp32_to_fp16(dist(rng));
            h1[i] = ggml_fp32_to_fp16(dist(rng));
        }
    } else if (cb.type == GGML_TYPE_BF16) {
        auto * h0 = reinterpret_cast<ggml_bf16_t *>(cb.h_init[0].data());
        auto * h1 = reinterpret_cast<ggml_bf16_t *>(cb.h_init[1].data());
        for (size_t i = 0; i < total; ++i) {
            h0[i] = ggml_fp32_to_bf16(dist(rng));
            h1[i] = ggml_fp32_to_bf16(dist(rng));
        }
    }
    cb.upload_init(streams);
}

static uint64_t count_bitdiffs(
        const std::vector<float> & got,
        const std::vector<float> & ref,
        const char * tag,
        bool log_first) {
    if (got.size() != ref.size()) {
        return std::max(got.size(), ref.size());
    }
    if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0) {
        return 0;
    }
    uint64_t diffs = 0;
    bool logged = false;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t ug = 0, ur = 0;
        std::memcpy(&ug, &got[i], 4);
        std::memcpy(&ur, &ref[i], 4);
        if (ug != ur) {
            ++diffs;
            if (log_first && !logged) {
                logged = true;
                std::fprintf(stderr, "BITDIFF %s at idx %zu: got %.9g (0x%08x) vs ref %.9g (0x%08x)\n",
                             tag, i, got[i], ug, ref[i], ur);
            }
        }
    }
    return diffs;
}

static uint64_t count_byte_elem_diffs(
        const std::vector<uint8_t> & got,
        const std::vector<uint8_t> & ref,
        size_t elem_bytes,
        const char * tag,
        bool log_first) {
    if (got.size() != ref.size()) {
        return std::max(got.size(), ref.size()) / std::max<size_t>(1, elem_bytes);
    }
    if (std::memcmp(got.data(), ref.data(), got.size()) == 0) {
        return 0;
    }
    const size_t n = got.size() / elem_bytes;
    uint64_t diffs = 0;
    bool logged = false;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(got.data() + i * elem_bytes, ref.data() + i * elem_bytes, elem_bytes) != 0) {
            ++diffs;
            if (log_first && !logged) {
                logged = true;
                uint32_t ug = 0, ur = 0;
                std::memcpy(&ug, got.data() + i * elem_bytes, std::min<size_t>(4, elem_bytes));
                std::memcpy(&ur, ref.data() + i * elem_bytes, std::min<size_t>(4, elem_bytes));
                std::fprintf(stderr, "BITDIFF %s at elem %zu: got 0x%08x vs ref 0x%08x\n", tag, i, ug, ur);
            }
        }
    }
    return diffs;
}

static void run_eager_chain(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t          be[2],
        ChainBuffers          & cb,
        cudaStream_t            streams[2],
        int                     skew_dev,
        const std::vector<uint64_t> * skew_cycles,
        uint64_t              * d_skew_sink[2]) {
    for (int k = 0; k < cb.n_ar; ++k) {
        if (skew_dev >= 0 && skew_cycles != nullptr && (*skew_cycles)[k] > 0) {
            CUDA_CK(cudaSetDevice(skew_dev));
            k_skew_delay<<<1, 1, 0, streams[skew_dev]>>>((*skew_cycles)[k], d_skew_sink[skew_dev]);
            CUDA_CK(cudaGetLastError());
        }
        ggml_tensor * pair[2] = { cb.t[0][k], cb.t[1][k] };
        if (!ggml_cuda_ar_allreduce(p, be, pair)) {
            std::fprintf(stderr, "ggml_cuda_ar_allreduce returned false at k=%d\n", k);
            std::_Exit(1);
        }
    }
}

static void capture_graph_chain(
        ggml_cuda_ar_pipeline * p_ls,
        ggml_backend_t          be[2],
        ChainBuffers          & cb,
        cudaStream_t            streams[2],
        int                     skew_dev,
        const std::vector<uint64_t> * skew_cycles,
        uint64_t              * d_skew_sink[2],
        cudaGraph_t             graphs[2],
        cudaGraphExec_t         execs[2]) {
    sync_both(streams);
    ggml_cuda_ar_lockstep_capture_begin(p_ls, cb.n_ar);
    for (int d = 0; d < 2; ++d) {
        CUDA_CK(cudaSetDevice(d));
        CUDA_CK(cudaStreamBeginCapture(streams[d], cudaStreamCaptureModeRelaxed));
    }

    run_eager_chain(p_ls, be, cb, streams, skew_dev, skew_cycles, d_skew_sink);

    for (int d = 0; d < 2; ++d) {
        CUDA_CK(cudaSetDevice(d));
        CUDA_CK(cudaStreamEndCapture(streams[d], &graphs[d]));
    }
    ggml_cuda_ar_lockstep_capture_end(p_ls);

    for (int d = 0; d < 2; ++d) {
        CUDA_CK(cudaSetDevice(d));
#if CUDART_VERSION >= 12000
        CUDA_CK(cudaGraphInstantiate(&execs[d], graphs[d], 0));
#else
        CUDA_CK(cudaGraphInstantiate(&execs[d], graphs[d], nullptr, nullptr, 0));
#endif
    }
}

static void launch_graph_pair(cudaGraphExec_t execs[2], cudaStream_t streams[2]) {
    CUDA_CK(cudaSetDevice(0));
    CUDA_CK(cudaGraphLaunch(execs[0], streams[0]));
    CUDA_CK(cudaSetDevice(1));
    CUDA_CK(cudaGraphLaunch(execs[1], streams[1]));
}

struct SuiteSummary {
    double   a_us = 0.0;
    double   b_us = 0.0;
    double   c_us = 0.0;
    uint64_t total_bitdiff = 0;
};

static SuiteSummary run_suite(
        const char            * payload_label,
        int                     count,
        int                     n_ar,
        int                     replays,
        int                     timing_iters,
        int                     skew_dev,
        const uint64_t          cycles_per_us[2],
        uint64_t              * d_skew_sink[2],
        ggml_cuda_ar_pipeline * p_stock,
        ggml_cuda_ar_pipeline * p_ls,
        ggml_backend_t          be[2],
        cudaStream_t            streams[2],
        HangWatchdog          & watchdog,
        uint32_t                base_seed) {
    SuiteSummary sum{};
    ChainBuffers cb(be, n_ar, count);
    const bool inject_skew = skew_dev >= 0;

    std::vector<uint64_t> skew_cycles(n_ar, 0);
    if (inject_skew) {
        std::mt19937 srng(base_seed ^ 0x51e7u ^ (uint32_t) skew_dev);
        std::uniform_int_distribution<int> us_dist(350, 650);
        for (int k = 0; k < n_ar; ++k) {
            if (k % 7 == 0) {
                skew_cycles[k] = (uint64_t) us_dist(srng) * cycles_per_us[skew_dev];
            }
        }
    }
    const std::vector<uint64_t> * skew_ptr = inject_skew ? &skew_cycles : nullptr;
    const char * arm_b_name = !inject_skew ? "B" : (skew_dev == 0 ? "B_skew0" : "B_skew1");
    const char * arm_c_name = !inject_skew ? "C" : (skew_dev == 0 ? "C_skew0" : "C_skew1");

    cudaGraph_t     graphs[2] = {};
    cudaGraphExec_t execs[2]  = {};
    capture_graph_chain(p_ls, be, cb, streams, skew_dev, skew_ptr, d_skew_sink, graphs, execs);

    uint64_t diff_a = 0, diff_b = 0, diff_c = 0;

    // 1) Full-range 1-replay bit-exactness check vs Arm A (both cards).
    {
        fill_full_range(cb, streams, base_seed + 1u);
        std::vector<float> ref_a[2], out_b[2], out_c[2];

        watchdog.begin("A", payload_label, n_ar);
        cb.reset_work(streams);
        sync_both(streams);
        run_eager_chain(p_stock, be, cb, streams, -1, nullptr, d_skew_sink);
        sync_both(streams);
        watchdog.end();
        cb.download_work(ref_a, streams);
        diff_a += count_bitdiffs(ref_a[0], ref_a[1], "A_card0_vs_card1", true);

        watchdog.begin(arm_b_name, payload_label, n_ar);
        cb.reset_work(streams);
        sync_both(streams);
        run_eager_chain(p_ls, be, cb, streams, skew_dev, skew_ptr, d_skew_sink);
        sync_both(streams);
        watchdog.end();
        cb.download_work(out_b, streams);
        diff_b += count_bitdiffs(out_b[0], ref_a[0], "B_dev0_vs_A", true);
        diff_b += count_bitdiffs(out_b[1], ref_a[0], "B_dev1_vs_A", true);

        watchdog.begin(arm_c_name, payload_label, n_ar);
        cb.reset_work(streams);
        sync_both(streams);
        launch_graph_pair(execs, streams);
        sync_both(streams);
        ggml_cuda_ar_lockstep_note_graph_replay(p_ls, n_ar);
        watchdog.end();
        cb.download_work(out_c, streams);
        diff_c += count_bitdiffs(out_c[0], ref_a[0], "C_dev0_vs_A", true);
        diff_c += count_bitdiffs(out_c[1], ref_a[0], "C_dev1_vs_A", true);
    }

    // 2) Multi-replay zero-gap wraparound stress check (bit-exact vs Arm A).
    {
        const int batch_reps = inject_skew ? std::min(20, replays) : 80;
        const int total_reps = inject_skew ? replays : std::max(batch_reps, replays);
        const int n_batches  = (total_reps + batch_reps - 1) / batch_reps;

        std::vector<float> ref_a[2], expected, out_chk[2];
        for (int b = 0; b < n_batches; ++b) {
            const int reps_this = std::min(batch_reps, total_reps - b * batch_reps);
            fill_stress_batch(cb, streams, base_seed + 1000u + (uint32_t) b);

            watchdog.begin("A", payload_label, n_ar);
            cb.reset_work(streams);
            sync_both(streams);
            run_eager_chain(p_stock, be, cb, streams, -1, nullptr, d_skew_sink);
            sync_both(streams);
            watchdog.end();
            cb.download_work(ref_a, streams);
            diff_a += count_bitdiffs(ref_a[0], ref_a[1], "A_stress_sym", b == 0);

            expected.resize(ref_a[0].size());
            for (size_t i = 0; i < ref_a[0].size(); ++i) {
                expected[i] = std::ldexp(ref_a[0][i], reps_this - 1);
            }

            if (b < 2) {
                watchdog.begin(arm_b_name, payload_label, n_ar);
                cb.reset_work(streams);
                sync_both(streams);
                for (int r = 0; r < reps_this; ++r) {
                    run_eager_chain(p_ls, be, cb, streams, skew_dev, skew_ptr, d_skew_sink);
                }
                sync_both(streams);
                watchdog.end();
                cb.download_work(out_chk, streams);
                diff_b += count_bitdiffs(out_chk[0], expected, "B_stress_dev0", b == 0);
                diff_b += count_bitdiffs(out_chk[1], expected, "B_stress_dev1", b == 0);
            }

            watchdog.begin(arm_c_name, payload_label, n_ar);
            cb.reset_work(streams);
            sync_both(streams);
            for (int r = 0; r < reps_this; ++r) {
                launch_graph_pair(execs, streams);
            }
            sync_both(streams);
            ggml_cuda_ar_lockstep_note_graph_replay(p_ls, n_ar);
            watchdog.end();
            cb.download_work(out_chk, streams);
            diff_c += count_bitdiffs(out_chk[0], expected, "C_stress_dev0", b == 0);
            diff_c += count_bitdiffs(out_chk[1], expected, "C_stress_dev1", b == 0);
        }
    }

    // 3) Timing (median wall-clock microseconds per full n_ar chain).
    auto time_arm = [&](const char * arm_name, auto && fn, int warmup, int iters) -> double {
        fill_stress_batch(cb, streams, base_seed + 9999u);
        for (int w = 0; w < warmup; ++w) {
            watchdog.begin(arm_name, payload_label, n_ar);
            cb.reset_work(streams);
            sync_both(streams);
            fn();
            sync_both(streams);
            watchdog.end();
        }
        std::vector<double> samples;
        samples.reserve(iters);
        for (int it = 0; it < iters; ++it) {
            watchdog.begin(arm_name, payload_label, n_ar);
            cb.reset_work(streams);
            sync_both(streams);
            const auto t0 = std::chrono::steady_clock::now();
            fn();
            sync_both(streams);
            const auto t1 = std::chrono::steady_clock::now();
            watchdog.end();
            samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };

    const int warmup = inject_skew ? 2 : 10;
    const int iters  = inject_skew ? 5 : timing_iters;

    if (!inject_skew) {
        sum.a_us = time_arm("A", [&]() {
            run_eager_chain(p_stock, be, cb, streams, -1, nullptr, d_skew_sink);
        }, warmup, iters);
        std::printf("ARBENCH A %s n %d total_us %.2f per_ar_us %.2f bitdiff %llu hangs 0\n",
                    payload_label, n_ar, sum.a_us, sum.a_us / (double) n_ar,
                    (unsigned long long) diff_a);
        std::fflush(stdout);
    }

    sum.b_us = time_arm(arm_b_name, [&]() {
        run_eager_chain(p_ls, be, cb, streams, skew_dev, skew_ptr, d_skew_sink);
    }, warmup, iters);
    std::printf("ARBENCH %s %s n %d total_us %.2f per_ar_us %.2f bitdiff %llu hangs 0\n",
                arm_b_name, payload_label, n_ar, sum.b_us, sum.b_us / (double) n_ar,
                (unsigned long long) diff_b);
    std::fflush(stdout);

    sum.c_us = time_arm(arm_c_name, [&]() {
        launch_graph_pair(execs, streams);
    }, warmup, iters);
    ggml_cuda_ar_lockstep_note_graph_replay(p_ls, n_ar);
    std::printf("ARBENCH %s %s n %d total_us %.2f per_ar_us %.2f bitdiff %llu hangs 0\n",
                arm_c_name, payload_label, n_ar, sum.c_us, sum.c_us / (double) n_ar,
                (unsigned long long) diff_c);
    std::fflush(stdout);

    for (int d = 0; d < 2; ++d) {
        CUDA_CK(cudaSetDevice(d));
        CUDA_CK(cudaGraphExecDestroy(execs[d]));
        CUDA_CK(cudaGraphDestroy(graphs[d]));
    }

    sum.total_bitdiff = diff_a + diff_b + diff_c;
    return sum;
}

// Regression test for Bug (a): stock multi-chunk chunked path (> 1 MiB with
// COPY_THRESHOLD=0) wraps the 2-slot pool across chunks 0 -> 2 and across
// back-to-back un-synced multi-chunk calls.
// When neg_control == true (--neg-control / GGML_TEST_AR_NEG_CONTROL=1),
// intentionally omits cross-stream synchronization in the 4 x 2.5 MiB chained
// wrap (injecting a side-stream overwrite racing the in-flight multi-chunk AR
// without waiting on the stream fence) so the verifier MUST fail with bitdiff > 0.
static uint64_t test_stock_multichunk_wrap(
        ggml_backend_t be[2],
        cudaStream_t   streams[2],
        HangWatchdog & watchdog,
        bool           neg_control = false,
        const uint64_t cycles_per_us[2] = nullptr,
        uint64_t     * d_skew_sink[2]   = nullptr) {
    set_env_var("GGML_CUDA_AR_P2P", "0");
    set_env_var("GGML_CUDA_AR_Q8", "0");
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
    set_env_var("GGML_CUDA_TS_AR_POOL", "0");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "0");
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "0");
    const int devs[2] = { 0, 1 };
    ggml_cuda_ar_pipeline * p_mc = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_mc) {
        std::fprintf(stderr, "FAIL: stock multichunk pipeline_init returned null\n");
        return 1;
    }

    // 2.5 MiB = 655,360 floats -> 3 chunks (1 MiB + 1 MiB + 0.5 MiB), wrapping 2 slots.
    const int count = 655360;
    uint64_t diffs = 0;
    if (!neg_control) {
        ChainBuffers cb(be, 1, count);
        std::vector<float> expected(count), out[2];
        for (int it = 0; it < 10; ++it) {
            fill_stress_batch(cb, streams, 0x77770000u + (uint32_t) it);
            const float * h0 = cb.h_init_f32(0);
            const float * h1 = cb.h_init_f32(1);
            for (int i = 0; i < count; ++i) {
                expected[i] = h0[i] + h1[i];
            }
            watchdog.begin("A_multichunk", "2560KiB", 1);
            cb.reset_work(streams);
            sync_both(streams);
            ggml_tensor * pair[2] = { cb.t[0][0], cb.t[1][0] };
            if (!ggml_cuda_ar_allreduce(p_mc, be, pair)) {
                std::fprintf(stderr, "FAIL: stock multichunk allreduce returned false\n");
                diffs += 1;
                watchdog.end();
                break;
            }
            sync_both(streams);
            watchdog.end();
            cb.download_work(out, streams);
            diffs += count_bitdiffs(out[0], expected, "multichunk_dev0", it == 0);
            diffs += count_bitdiffs(out[1], expected, "multichunk_dev1", it == 0);
        }
    }

    // Back-to-back un-synced 4 x 2.5 MiB chain (12 chunks wrapping 2 slots continuously).
    {
        const int n_chain = 4;
        ChainBuffers cb(be, n_chain, count);
        std::vector<float> expected((size_t) n_chain * count), out[2];
        cudaStream_t neg_side_stream = nullptr;
        if (neg_control) {
            CUDA_CK(cudaSetDevice(0));
            CUDA_CK(cudaStreamCreateWithFlags(&neg_side_stream, cudaStreamNonBlocking));
        }
        const int n_iters = neg_control ? 3 : 5;
        for (int it = 0; it < n_iters; ++it) {
            fill_stress_batch(cb, streams, 0x88880000u + (uint32_t) it);
            const float * h0 = cb.h_init_f32(0);
            const float * h1 = cb.h_init_f32(1);
            for (size_t i = 0; i < expected.size(); ++i) {
                expected[i] = h0[i] + h1[i];
            }
            watchdog.begin(neg_control ? "A_multichunk_neg_control" : "A_multichunk_chain4", "2560KiB", n_chain);
            cb.reset_work(streams);
            sync_both(streams);
            for (int k = 0; k < n_chain; ++k) {
                if (neg_control && k == 2) {
                    // Simulate a missing slot-wrap / cross-stream fence: delay streams[0]
                    // briefly while an un-fenced side stream clobbers tensor k on GPU0
                    // (reproducing a wrap-around race where the next chunk overwrites live data).
                    CUDA_CK(cudaSetDevice(0));
                    if (cycles_per_us != nullptr && d_skew_sink != nullptr && d_skew_sink[0] != nullptr) {
                        k_skew_delay<<<1, 1, 0, streams[0]>>>(cycles_per_us[0] * 400u, d_skew_sink[0]);
                    }
                    CUDA_CK(cudaMemsetAsync(cb.t[0][k]->data, 0, (size_t) count * sizeof(float), neg_side_stream));
                }
                ggml_tensor * pair[2] = { cb.t[0][k], cb.t[1][k] };
                if (!ggml_cuda_ar_allreduce(p_mc, be, pair)) {
                    std::fprintf(stderr, "FAIL: stock multichunk chain allreduce returned false\n");
                    diffs += 1;
                    break;
                }
            }
            if (neg_side_stream) {
                CUDA_CK(cudaSetDevice(0));
                CUDA_CK(cudaStreamSynchronize(neg_side_stream));
            }
            sync_both(streams);
            watchdog.end();
            cb.download_work(out, streams);
            diffs += count_bitdiffs(out[0], expected, neg_control ? "neg_control_dev0" : "multichunk_chain4_dev0", it == 0);
            diffs += count_bitdiffs(out[1], expected, neg_control ? "neg_control_dev1" : "multichunk_chain4_dev1", it == 0);
        }
        if (neg_side_stream) {
            CUDA_CK(cudaSetDevice(0));
            CUDA_CK(cudaStreamDestroy(neg_side_stream));
        }
    }

    ggml_cuda_ar_pipeline_free(p_mc);
    set_env_var("GGML_CUDA_AR_P2P", nullptr);
    if (neg_control) {
        std::printf("NEG_CONTROL stock_multichunk_wrap_2560KiB chain4 3 bitdiff %llu (%s)\n",
                    (unsigned long long) diffs, diffs > 0 ? "DETECTED_AS_EXPECTED" : "MISSED_BUG");
    } else {
        std::printf("UNIT stock_multichunk_wrap_2560KiB iters 10 chain4 5 bitdiff %llu\n",
                    (unsigned long long) diffs);
    }
    std::fflush(stdout);
    return diffs;
}

// Q4: verify F32->BF16 wire (default BF16_THRESHOLD=1), F16, and BF16 across
// stock (A), lockstep eager (B), and lockstep captured graph (C) on even and odd chains.
static uint64_t test_wire_types(
        ggml_backend_t be[2],
        cudaStream_t   streams[2],
        HangWatchdog & watchdog) {
    struct WireCase {
        const char * name;
        ggml_type    type;
        const char * bf16_thresh;
        int          count;
    };
    const WireCase cases[] = {
        { "F32_bf16wire", GGML_TYPE_F32,  "1", 5120 },
        { "F16_native",   GGML_TYPE_F16,  "0", 5120 },
        { "BF16_native",  GGML_TYPE_BF16, "0", 5120 },
    };
    const int chain_lens[2] = { 8, 3 };
    const int devs[2] = { 0, 1 };
    uint64_t total_diffs = 0;
    uint64_t * no_sink[2] = { nullptr, nullptr };

    for (const auto & wc : cases) {
        set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
        set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", wc.bf16_thresh);
        set_env_var("GGML_CUDA_TS_AR_POOL", "0");
        set_env_var("GGML_CUDA_AR_Q8", "0");
        set_env_var("GGML_CUDA_AR_P2P", "0");
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
        ggml_cuda_ar_pipeline * p_a = ggml_cuda_ar_pipeline_init(devs, 2);
        set_env_var("GGML_CUDA_AR_LOCKSTEP", "1");
        ggml_cuda_ar_pipeline * p_l = ggml_cuda_ar_pipeline_init(devs, 2);
        if (!p_a || !p_l) {
            std::fprintf(stderr, "FAIL: wire test %s pipeline init failed\n", wc.name);
            ggml_cuda_ar_pipeline_free(p_a);
            ggml_cuda_ar_pipeline_free(p_l);
            return 1;
        }

        uint64_t diffs = 0;
        for (int n_ar : chain_lens) {
            ChainBuffers cb(be, n_ar, wc.count, wc.type);
            cudaGraph_t graphs[2] = {};
            cudaGraphExec_t execs[2] = {};
            capture_graph_chain(p_l, be, cb, streams, -1, nullptr, no_sink, graphs, execs);

            fill_typed_batch(cb, streams, 0x55550000u ^ (uint32_t) (wc.type * 97 + n_ar));
            std::vector<uint8_t> ref_a[2], out_b[2], out_c[2];

            watchdog.begin("A_wire", wc.name, n_ar);
            cb.reset_work(streams);
            sync_both(streams);
            run_eager_chain(p_a, be, cb, streams, -1, nullptr, no_sink);
            sync_both(streams);
            watchdog.end();
            cb.download_work_bytes(ref_a, streams);
            diffs += count_byte_elem_diffs(ref_a[0], ref_a[1], cb.elem_bytes, "wire_A_sym", true);

            watchdog.begin("B_wire", wc.name, n_ar);
            cb.reset_work(streams);
            sync_both(streams);
            run_eager_chain(p_l, be, cb, streams, -1, nullptr, no_sink);
            sync_both(streams);
            watchdog.end();
            cb.download_work_bytes(out_b, streams);
            diffs += count_byte_elem_diffs(out_b[0], ref_a[0], cb.elem_bytes, "wire_B_dev0", true);
            diffs += count_byte_elem_diffs(out_b[1], ref_a[0], cb.elem_bytes, "wire_B_dev1", true);

            watchdog.begin("C_wire", wc.name, n_ar);
            cb.reset_work(streams);
            sync_both(streams);
            launch_graph_pair(execs, streams);
            sync_both(streams);
            ggml_cuda_ar_lockstep_note_graph_replay(p_l, n_ar);
            watchdog.end();
            cb.download_work_bytes(out_c, streams);
            diffs += count_byte_elem_diffs(out_c[0], ref_a[0], cb.elem_bytes, "wire_C_dev0", true);
            diffs += count_byte_elem_diffs(out_c[1], ref_a[0], cb.elem_bytes, "wire_C_dev1", true);

            for (int d = 0; d < 2; ++d) {
                CUDA_CK(cudaSetDevice(d));
                CUDA_CK(cudaGraphExecDestroy(execs[d]));
                CUDA_CK(cudaGraphDestroy(graphs[d]));
            }
        }

        ggml_cuda_ar_pipeline_free(p_l);
        ggml_cuda_ar_pipeline_free(p_a);
        std::printf("UNIT wire_%s chains 8,3 bitdiff %llu\n", wc.name, (unsigned long long) diffs);
        std::fflush(stdout);
        total_diffs += diffs;
    }
    return total_diffs;
}

// Q4: test eager <-> graph replay transitions with ZERO host sync between calls.
// Exercises 1, 2, and 3 eager ARs between consecutive graph launches for both
// even (last_slot=1) and odd (last_slot=2) captured chains.
static uint64_t test_eager_graph_mix(
        ggml_cuda_ar_pipeline * p_stock,
        ggml_cuda_ar_pipeline * p_ls,
        ggml_backend_t          be[2],
        cudaStream_t            streams[2],
        HangWatchdog          & watchdog) {
    const int graph_lens[3] = { 120, 113, 3 };
    const int eager_counts[4] = { 1, 2, 3, 1 };
    const int count = 5120;
    uint64_t total_diffs = 0;
    uint64_t * no_sink[2] = { nullptr, nullptr };

    for (int n_ar : graph_lens) {
        ChainBuffers cb_g(be, n_ar, count);
        ChainBuffers cb_e(be, 3, count);
        cudaGraph_t graphs[2] = {};
        cudaGraphExec_t execs[2] = {};
        capture_graph_chain(p_ls, be, cb_g, streams, -1, nullptr, no_sink, graphs, execs);

        fill_stress_batch(cb_g, streams, 0x91000000u + (uint32_t) n_ar);
        fill_stress_batch(cb_e, streams, 0x92000000u + (uint32_t) n_ar);

        // Compute 1-step stock references for both graph and eager tensors.
        std::vector<float> ref_g[2], ref_e[2];
        cb_g.reset_work(streams);
        cb_e.reset_work(streams);
        sync_both(streams);
        run_eager_chain(p_stock, be, cb_g, streams, -1, nullptr, no_sink);
        run_eager_chain(p_stock, be, cb_e, streams, -1, nullptr, no_sink);
        sync_both(streams);
        cb_g.download_work(ref_g, streams);
        cb_e.download_work(ref_e, streams);

        // 8 rounds x (4 graph launches = 32 graph doublings; eager slot 0 = 32, slot 1 = 16, slot 2 = 8).
        const int rounds = 8;
        const int g_reps = rounds * 4;
        const int e_reps[3] = { rounds * 4, rounds * 2, rounds * 1 };

        watchdog.begin("C_eager_mix", "20KiB", n_ar);
        cb_g.reset_work(streams);
        cb_e.reset_work(streams);
        sync_both(streams);

        for (int r = 0; r < rounds; ++r) {
            for (int p = 0; p < 4; ++p) {
                for (int e = 0; e < eager_counts[p]; ++e) {
                    ggml_tensor * epair[2] = { cb_e.t[0][e], cb_e.t[1][e] };
                    if (!ggml_cuda_ar_allreduce(p_ls, be, epair)) {
                        std::fprintf(stderr, "FAIL: eager_mix eager AR returned false\n");
                        std::_Exit(1);
                    }
                }
                launch_graph_pair(execs, streams);
                ggml_cuda_ar_lockstep_note_graph_replay(p_ls, n_ar);
            }
        }
        sync_both(streams);
        watchdog.end();

        std::vector<float> out_g[2], out_e[2];
        cb_g.download_work(out_g, streams);
        cb_e.download_work(out_e, streams);

        std::vector<float> exp_g(ref_g[0].size()), exp_e(ref_e[0].size());
        for (size_t i = 0; i < ref_g[0].size(); ++i) {
            exp_g[i] = std::ldexp(ref_g[0][i], g_reps - 1);
        }
        for (int e = 0; e < 3; ++e) {
            for (int i = 0; i < count; ++i) {
                const size_t idx = (size_t) e * count + i;
                exp_e[idx] = std::ldexp(ref_e[0][idx], e_reps[e] - 1);
            }
        }

        uint64_t diffs = 0;
        diffs += count_bitdiffs(out_g[0], exp_g, "mix_graph_dev0", true);
        diffs += count_bitdiffs(out_g[1], exp_g, "mix_graph_dev1", true);
        diffs += count_bitdiffs(out_e[0], exp_e, "mix_eager_dev0", true);
        diffs += count_bitdiffs(out_e[1], exp_e, "mix_eager_dev1", true);
        total_diffs += diffs;

        std::printf("UNIT eager_graph_mix_n%d rounds %d bitdiff %llu hangs 0\n",
                    n_ar, rounds, (unsigned long long) diffs);
        std::fflush(stdout);

        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaGraphExecDestroy(execs[d]));
            CUDA_CK(cudaGraphDestroy(graphs[d]));
        }
    }
    return total_diffs;
}

// L1: verify GGML_CUDA_TS_AR_POOL (larger slot pool + event-driven cudaStreamWaitEvent):
//   1) pool=16 on 120 x 20 KiB: full-range + 80 un-synced chains (9,600 ARs = 600 wraps) + timing
//   2) pool=16 on 120 x 20 KiB with ~500 us random skew on GPU0 and GPU1 (10 un-synced chains each)
//   3) pool=64 cap-clamp (-> 32) on 48 x 20 KiB x 5 un-synced chains + GPU1 skew
//   4) pool=16 multi-chunk wrap (COPY_THRESHOLD=0, 4 x 2.5 MiB x 3 = 36 chunks)
//   5) interleaved copy-engine (1.5 MiB) <-> chunked (20 KiB) wrapping 16 slots:
//      - lockstep=0 + TS_AR_POOL=16 (L1)
//      - lockstep=1 + TS_AR_POOL=16 (L01 stacked, with GPU0 skew)
//      - lockstep=1 + TS_AR_POOL=2 (floor-clamp to 3, odd 3-AR eager + graph)
static uint64_t test_large_pool(
        ggml_cuda_ar_pipeline * p_stock,
        ggml_backend_t          be[2],
        cudaStream_t            streams[2],
        int                     timing_iters,
        const uint64_t          cycles_per_us[2],
        uint64_t              * d_skew_sink[2],
        HangWatchdog          & watchdog) {
    const int devs[2] = { 0, 1 };
    uint64_t total_diffs = 0;

    // 1) + 2) pool=16, lockstep=0, 120 x 20 KiB: full-range, 600-wrap stress, skew0/skew1, timing.
    set_env_var("GGML_CUDA_AR_P2P", "0");
    set_env_var("GGML_CUDA_AR_Q8", "0");
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
    set_env_var("GGML_CUDA_TS_AR_POOL", "16");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "0");
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
    ggml_cuda_ar_pipeline * p_pool16 = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_pool16 || ggml_cuda_ar_pipeline_is_lockstep(p_pool16)) {
        std::fprintf(stderr, "FAIL: large_pool(16) pipeline init failed\n");
        set_env_var("GGML_CUDA_TS_AR_POOL", nullptr);
        return 1;
    }

    uint64_t diff_p16 = 0;
    {
        const int n_ar = 120;
        const int count = 5120;
        ChainBuffers cb(be, n_ar, count);
        std::vector<float> ref_a[2], out[2], expected;

        // 1a) Full-range 1-replay bit-exactness vs stock Arm A.
        fill_full_range(cb, streams, 0xA1160001u);
        watchdog.begin("A_ref_p16", "20KiB", n_ar);
        cb.reset_work(streams);
        sync_both(streams);
        run_eager_chain(p_stock, be, cb, streams, -1, nullptr, d_skew_sink);
        sync_both(streams);
        watchdog.end();
        cb.download_work(ref_a, streams);

        watchdog.begin("P16_full", "20KiB", n_ar);
        cb.reset_work(streams);
        sync_both(streams);
        run_eager_chain(p_pool16, be, cb, streams, -1, nullptr, d_skew_sink);
        sync_both(streams);
        watchdog.end();
        cb.download_work(out, streams);
        diff_p16 += count_bitdiffs(out[0], ref_a[0], "P16_full_dev0", true);
        diff_p16 += count_bitdiffs(out[1], ref_a[0], "P16_full_dev1", true);

        // 1b) 80 back-to-back un-synced chains = 9,600 ARs = 600 full wraps of pool=16.
        const int stress_reps = 80;
        fill_stress_batch(cb, streams, 0xA1160002u);
        cb.reset_work(streams);
        sync_both(streams);
        run_eager_chain(p_stock, be, cb, streams, -1, nullptr, d_skew_sink);
        sync_both(streams);
        cb.download_work(ref_a, streams);
        expected.resize(ref_a[0].size());
        for (size_t i = 0; i < ref_a[0].size(); ++i) {
            expected[i] = std::ldexp(ref_a[0][i], stress_reps - 1);
        }

        watchdog.begin("P16_wrap600", "20KiB", n_ar);
        cb.reset_work(streams);
        sync_both(streams);
        for (int r = 0; r < stress_reps; ++r) {
            run_eager_chain(p_pool16, be, cb, streams, -1, nullptr, d_skew_sink);
        }
        sync_both(streams);
        watchdog.end();
        cb.download_work(out, streams);
        diff_p16 += count_bitdiffs(out[0], expected, "P16_wrap600_dev0", true);
        diff_p16 += count_bitdiffs(out[1], expected, "P16_wrap600_dev1", true);

        // 1c) Timing median across timing_iters iterations (comparable to ARBENCH A/B/C).
        const int warmup = 10;
        for (int w = 0; w < warmup; ++w) {
            watchdog.begin("P16_warm", "20KiB", n_ar);
            cb.reset_work(streams);
            sync_both(streams);
            run_eager_chain(p_pool16, be, cb, streams, -1, nullptr, d_skew_sink);
            sync_both(streams);
            watchdog.end();
        }
        std::vector<double> samples;
        samples.reserve(timing_iters);
        for (int it = 0; it < timing_iters; ++it) {
            watchdog.begin("P16_time", "20KiB", n_ar);
            cb.reset_work(streams);
            sync_both(streams);
            const auto t0 = std::chrono::steady_clock::now();
            run_eager_chain(p_pool16, be, cb, streams, -1, nullptr, d_skew_sink);
            sync_both(streams);
            const auto t1 = std::chrono::steady_clock::now();
            watchdog.end();
            samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(samples.begin(), samples.end());
        const double p16_us = samples[samples.size() / 2];
        std::printf("ARBENCH P16 20KiB n %d total_us %.2f per_ar_us %.2f bitdiff %llu hangs 0\n",
                    n_ar, p16_us, p16_us / (double) n_ar, (unsigned long long) diff_p16);
        std::fflush(stdout);

        // 2) Injected ~500 us random skew on GPU0 and GPU1 (10 un-synced chains = 75 wraps each).
        const int skew_reps = 10;
        for (int sdev = 0; sdev < 2; ++sdev) {
            std::vector<uint64_t> skew_cycles(n_ar, 0);
            std::mt19937 srng(0xA1160010u ^ (uint32_t) sdev);
            std::uniform_int_distribution<int> us_dist(350, 650);
            for (int k = 0; k < n_ar; ++k) {
                if (k % 7 == 0) {
                    skew_cycles[k] = (uint64_t) us_dist(srng) * cycles_per_us[sdev];
                }
            }
            for (size_t i = 0; i < ref_a[0].size(); ++i) {
                expected[i] = std::ldexp(ref_a[0][i], skew_reps - 1);
            }
            watchdog.begin(sdev == 0 ? "P16_skew0" : "P16_skew1", "20KiB", n_ar);
            cb.reset_work(streams);
            sync_both(streams);
            for (int r = 0; r < skew_reps; ++r) {
                run_eager_chain(p_pool16, be, cb, streams, sdev, &skew_cycles, d_skew_sink);
            }
            sync_both(streams);
            watchdog.end();
            cb.download_work(out, streams);
            diff_p16 += count_bitdiffs(out[0], expected, sdev == 0 ? "P16_skew0_dev0" : "P16_skew1_dev0", true);
            diff_p16 += count_bitdiffs(out[1], expected, sdev == 0 ? "P16_skew0_dev1" : "P16_skew1_dev1", true);
        }
    }
    total_diffs += diff_p16;

    // 5a) Interleaved copy-engine (1.5 MiB) <-> chunked (20 KiB) on pool=16, lockstep=0 (20 rounds = 40 ARs).
    {
        const int rounds = 20;
        ChainBuffers cb_big(be, 1, 393216); // 1.5 MiB (> 1 MiB COPY_THRESHOLD)
        ChainBuffers cb_sml(be, 1, 5120);   // 20 KiB (< 1 MiB COPY_THRESHOLD)
        fill_stress_batch(cb_big, streams, 0xA1160020u);
        fill_stress_batch(cb_sml, streams, 0xA1160021u);

        std::vector<float> exp_big(cb_big.count), exp_sml(cb_sml.count), out_big[2], out_sml[2];
        for (int i = 0; i < cb_big.count; ++i) {
            exp_big[i] = std::ldexp(cb_big.h_init_f32(0)[i] + cb_big.h_init_f32(1)[i], rounds - 1);
        }
        for (int i = 0; i < cb_sml.count; ++i) {
            exp_sml[i] = std::ldexp(cb_sml.h_init_f32(0)[i] + cb_sml.h_init_f32(1)[i], rounds - 1);
        }

        watchdog.begin("P16_ce_chunk_mix", "1536KiB+20KiB", rounds * 2);
        cb_big.reset_work(streams);
        cb_sml.reset_work(streams);
        sync_both(streams);
        for (int r = 0; r < rounds; ++r) {
            ggml_tensor * p_big[2] = { cb_big.t[0][0], cb_big.t[1][0] };
            ggml_tensor * p_sml[2] = { cb_sml.t[0][0], cb_sml.t[1][0] };
            if (!ggml_cuda_ar_allreduce(p_pool16, be, p_big) ||
                !ggml_cuda_ar_allreduce(p_pool16, be, p_sml)) {
                std::fprintf(stderr, "FAIL: P16_ce_chunk_mix allreduce returned false\n");
                total_diffs += 1;
                break;
            }
        }
        sync_both(streams);
        watchdog.end();
        cb_big.download_work(out_big, streams);
        cb_sml.download_work(out_sml, streams);
        total_diffs += count_bitdiffs(out_big[0], exp_big, "P16_mix_big_dev0", true);
        total_diffs += count_bitdiffs(out_big[1], exp_big, "P16_mix_big_dev1", true);
        total_diffs += count_bitdiffs(out_sml[0], exp_sml, "P16_mix_sml_dev0", true);
        total_diffs += count_bitdiffs(out_sml[1], exp_sml, "P16_mix_sml_dev1", true);
    }
    ggml_cuda_ar_pipeline_free(p_pool16);

    // 3) Oversized env cap-clamp (GGML_CUDA_TS_AR_POOL=64 -> capped to 32) + wrap + GPU1 skew.
    set_env_var("GGML_CUDA_AR_P2P", "0");
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
    set_env_var("GGML_CUDA_TS_AR_POOL", "64");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "0");
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
    ggml_cuda_ar_pipeline * p_cap32 = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_cap32) {
        std::fprintf(stderr, "FAIL: large_pool(64->32) pipeline init failed\n");
        set_env_var("GGML_CUDA_TS_AR_POOL", nullptr);
        return total_diffs + 1;
    }
    {
        const int n_ar = 48;
        const int reps = 5;
        ChainBuffers cb(be, n_ar, 5120);
        fill_stress_batch(cb, streams, 0xA1160030u);
        std::vector<float> expected((size_t) n_ar * 5120), out[2];
        for (size_t i = 0; i < expected.size(); ++i) {
            expected[i] = std::ldexp(cb.h_init_f32(0)[i] + cb.h_init_f32(1)[i], reps - 1);
        }
        std::vector<uint64_t> skew_cycles(n_ar, 0);
        for (int k = 0; k < n_ar; k += 7) {
            skew_cycles[k] = 450u * cycles_per_us[1];
        }
        watchdog.begin("P32_cap_skew1", "20KiB", n_ar);
        cb.reset_work(streams);
        sync_both(streams);
        for (int r = 0; r < reps; ++r) {
            run_eager_chain(p_cap32, be, cb, streams, 1, &skew_cycles, d_skew_sink);
        }
        sync_both(streams);
        watchdog.end();
        cb.download_work(out, streams);
        total_diffs += count_bitdiffs(out[0], expected, "P32_cap_dev0", true);
        total_diffs += count_bitdiffs(out[1], expected, "P32_cap_dev1", true);
    }
    ggml_cuda_ar_pipeline_free(p_cap32);

    // 4) Multi-chunk wrap with pool=16 (COPY_THRESHOLD=0, 4 x 2.5 MiB x 3 = 36 chunks).
    set_env_var("GGML_CUDA_AR_P2P", "0");
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
    set_env_var("GGML_CUDA_TS_AR_POOL", "16");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "0");
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "0");
    ggml_cuda_ar_pipeline * p_mc16 = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_mc16) {
        std::fprintf(stderr, "FAIL: large_pool multichunk pipeline init failed\n");
        set_env_var("GGML_CUDA_TS_AR_POOL", nullptr);
        return total_diffs + 1;
    }
    {
        const int n_chain = 4;
        const int count = 655360; // 2.5 MiB = 3 chunks
        const int reps = 3;       // 36 chunks > 2 x 16 slots
        ChainBuffers cb(be, n_chain, count);
        fill_stress_batch(cb, streams, 0xA1160040u);
        std::vector<float> expected((size_t) n_chain * count), out[2];
        for (size_t i = 0; i < expected.size(); ++i) {
            expected[i] = std::ldexp(cb.h_init_f32(0)[i] + cb.h_init_f32(1)[i], reps - 1);
        }
        watchdog.begin("P16_multichunk", "2560KiB", n_chain);
        cb.reset_work(streams);
        sync_both(streams);
        for (int r = 0; r < reps; ++r) {
            run_eager_chain(p_mc16, be, cb, streams, -1, nullptr, d_skew_sink);
        }
        sync_both(streams);
        watchdog.end();
        cb.download_work(out, streams);
        total_diffs += count_bitdiffs(out[0], expected, "P16_mc_dev0", true);
        total_diffs += count_bitdiffs(out[1], expected, "P16_mc_dev1", true);
    }
    ggml_cuda_ar_pipeline_free(p_mc16);

    // 5b) L01 stacked composition: GGML_CUDA_AR_LOCKSTEP=1 + GGML_CUDA_TS_AR_POOL=16
    //     interleaving copy-engine (1.5 MiB, wraps 16-slot event pool) and lockstep chunked (20 KiB) with GPU0 skew.
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "1");
    set_env_var("GGML_CUDA_TS_AR_POOL", "16");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "0");
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
    ggml_cuda_ar_pipeline * p_l01 = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_l01 || !ggml_cuda_ar_pipeline_is_lockstep(p_l01)) {
        std::fprintf(stderr, "FAIL: L01(lockstep+pool16) pipeline init failed\n");
        set_env_var("GGML_CUDA_TS_AR_POOL", nullptr);
        return total_diffs + 1;
    }
    {
        const int rounds = 20;
        ChainBuffers cb_big(be, 1, 393216);
        ChainBuffers cb_sml(be, 1, 5120);
        fill_stress_batch(cb_big, streams, 0xA1160050u);
        fill_stress_batch(cb_sml, streams, 0xA1160051u);
        std::vector<float> exp_big(cb_big.count), exp_sml(cb_sml.count), out_big[2], out_sml[2];
        for (int i = 0; i < cb_big.count; ++i) {
            exp_big[i] = std::ldexp(cb_big.h_init_f32(0)[i] + cb_big.h_init_f32(1)[i], rounds - 1);
        }
        for (int i = 0; i < cb_sml.count; ++i) {
            exp_sml[i] = std::ldexp(cb_sml.h_init_f32(0)[i] + cb_sml.h_init_f32(1)[i], rounds - 1);
        }

        watchdog.begin("L01_ce_ls_mix", "1536KiB+20KiB", rounds * 2);
        cb_big.reset_work(streams);
        cb_sml.reset_work(streams);
        sync_both(streams);
        for (int r = 0; r < rounds; ++r) {
            if (r % 5 == 0) {
                CUDA_CK(cudaSetDevice(0));
                k_skew_delay<<<1, 1, 0, streams[0]>>>(400u * cycles_per_us[0], d_skew_sink[0]);
                CUDA_CK(cudaGetLastError());
            }
            ggml_tensor * p_big[2] = { cb_big.t[0][0], cb_big.t[1][0] };
            ggml_tensor * p_sml[2] = { cb_sml.t[0][0], cb_sml.t[1][0] };
            if (!ggml_cuda_ar_allreduce(p_l01, be, p_big) ||
                !ggml_cuda_ar_allreduce(p_l01, be, p_sml)) {
                std::fprintf(stderr, "FAIL: L01_ce_ls_mix allreduce returned false\n");
                total_diffs += 1;
                break;
            }
        }
        sync_both(streams);
        watchdog.end();
        cb_big.download_work(out_big, streams);
        cb_sml.download_work(out_sml, streams);
        total_diffs += count_bitdiffs(out_big[0], exp_big, "L01_mix_big_dev0", true);
        total_diffs += count_bitdiffs(out_big[1], exp_big, "L01_mix_big_dev1", true);
        total_diffs += count_bitdiffs(out_sml[0], exp_sml, "L01_mix_sml_dev0", true);
        total_diffs += count_bitdiffs(out_sml[1], exp_sml, "L01_mix_sml_dev1", true);
    }
    ggml_cuda_ar_pipeline_free(p_l01);

    // 5c) Floor-clamp check: GGML_CUDA_AR_LOCKSTEP=1 + GGML_CUDA_TS_AR_POOL=2 -> clamps to 3
    //     so lockstep's odd 3-AR graph capture/replay (slot 2) remains safe and bit-exact.
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "1");
    set_env_var("GGML_CUDA_TS_AR_POOL", "2");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "0");
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
    ggml_cuda_ar_pipeline * p_l01_floor = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_l01_floor || !ggml_cuda_ar_pipeline_is_lockstep(p_l01_floor)) {
        std::fprintf(stderr, "FAIL: L01_floor(lockstep+pool2->3) pipeline init failed\n");
        set_env_var("GGML_CUDA_TS_AR_POOL", nullptr);
        return total_diffs + 1;
    }
    {
        const int n_ar = 3;
        const int reps = 8;
        ChainBuffers cb(be, n_ar, 5120);
        cudaGraph_t graphs[2] = {};
        cudaGraphExec_t execs[2] = {};
        capture_graph_chain(p_l01_floor, be, cb, streams, -1, nullptr, d_skew_sink, graphs, execs);
        fill_stress_batch(cb, streams, 0xA1160060u);
        std::vector<float> expected((size_t) n_ar * 5120), out[2];
        for (size_t i = 0; i < expected.size(); ++i) {
            expected[i] = std::ldexp(cb.h_init_f32(0)[i] + cb.h_init_f32(1)[i], reps - 1);
        }
        watchdog.begin("L01_floor3_odd", "20KiB", n_ar);
        cb.reset_work(streams);
        sync_both(streams);
        for (int r = 0; r < reps; ++r) {
            launch_graph_pair(execs, streams);
        }
        sync_both(streams);
        ggml_cuda_ar_lockstep_note_graph_replay(p_l01_floor, n_ar);
        watchdog.end();
        cb.download_work(out, streams);
        total_diffs += count_bitdiffs(out[0], expected, "L01_floor3_dev0", true);
        total_diffs += count_bitdiffs(out[1], expected, "L01_floor3_dev1", true);
        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaGraphExecDestroy(execs[d]));
            CUDA_CK(cudaGraphDestroy(graphs[d]));
        }
    }
    ggml_cuda_ar_pipeline_free(p_l01_floor);

    set_env_var("GGML_CUDA_TS_AR_POOL", nullptr);
    set_env_var("GGML_CUDA_AR_Q8", nullptr);
    std::printf("UNIT large_pool_wrap_skew pool16_600w_skew_cap32_mc_mix_l01 bitdiff %llu hangs 0\n",
                (unsigned long long) total_diffs);
    std::fflush(stdout);
    return total_diffs;
}

// ---------------------------------------------------------------------------
// T4 bounded peer wait (GGML_CUDA_AR_TIMEOUT_MS).  For the stock and the
// lockstep chunked kernel:
//   positive arm: 120 x 20 KiB eager chain with the bound on (200 ms) and a
//     ~20 ms skew on GPU1 every 7th AR, bit-identical to the same chain with
//     the bound off, error word 0;
//   negative control: GPU1's stream is held by a gate kernel so its AR never
//     starts; GPU0's AR must finish within a few bounds (no hang) with its
//     error bit set; after the gate opens GPU1 completes and reports no error.
// ---------------------------------------------------------------------------
// T5: GGML_CUDA_AR_TAGGED=1 (tagged 64-bit words on the BF16 wire, stock chunked path) vs the stock BF16-wire kernel.
// Bit-exact on both cards for decode sizes (20/80 KiB), odd tails (count % 4 = 1, 2, 3), a multi-chunk size (> 1 MiB of
// tagged wire: copy threshold raised so it stays on the chunked path) and ~500 us random skew on either card; then
// per-AR wall time of both pipelines on back-to-back chains of 120 x 20 KiB and 112 x 80 KiB (the microbench).
static uint64_t test_tagged(
        ggml_backend_t be[2],
        cudaStream_t   streams[2],
        HangWatchdog & watchdog,
        int            timing_iters,
        const uint64_t cycles_per_us[2],
        uint64_t     * d_skew_sink[2]) {
    const int devs[2] = { 0, 1 };
    set_env_var("GGML_CUDA_AR_P2P", "0");
    set_env_var("GGML_CUDA_AR_Q8", "0");
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "8388608");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "1");
    set_env_var("GGML_CUDA_TS_AR_POOL", "0");
    set_env_var("GGML_CUDA_AR_P2P", "0");
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
    set_env_var("GGML_CUDA_AR_TAGGED", "0");
    ggml_cuda_ar_pipeline * p_s = ggml_cuda_ar_pipeline_init(devs, 2);
    set_env_var("GGML_CUDA_AR_TAGGED", "1");
    ggml_cuda_ar_pipeline * p_t = ggml_cuda_ar_pipeline_init(devs, 2);
    set_env_var("GGML_CUDA_AR_TAGGED", nullptr);
    if (!p_s || !p_t) {
        std::fprintf(stderr, "FAIL: tagged test pipeline init failed\n");
        ggml_cuda_ar_pipeline_free(p_s);
        ggml_cuda_ar_pipeline_free(p_t);
        return 1;
    }
    std::mt19937_64 rng(20261129u);
    uint64_t total = 0;
    const int counts[] = { 5120, 20480, 5, 6, 7, 4099, 600000 };
    for (const int count : counts) {
        uint64_t diffs = 0;
        for (const int n_ar : { 8, 3 }) {
            for (int skew_dev = -1; skew_dev < 2; ++skew_dev) {
                ChainBuffers cb(be, n_ar, count, GGML_TYPE_F32);
                fill_typed_batch(cb, streams, 0x7a660000u ^ (uint32_t) (count * 31 + n_ar * 7 + skew_dev + 1));
                std::vector<uint64_t> skew((size_t) n_ar, 0);
                for (auto & c : skew) {
                    c = (rng() % 500) * cycles_per_us[skew_dev > 0 ? 1 : 0];
                }
                std::vector<uint8_t> ref[2], out[2];
                watchdog.begin("S_tagged_ref", "F32_bf16wire", n_ar);
                cb.reset_work(streams);
                sync_both(streams);
                run_eager_chain(p_s, be, cb, streams, -1, nullptr, d_skew_sink);
                sync_both(streams);
                watchdog.end();
                cb.download_work_bytes(ref, streams);
                diffs += count_byte_elem_diffs(ref[0], ref[1], cb.elem_bytes, "tagged_ref_sym", true);

                watchdog.begin("T_tagged", "F32_bf16wire", n_ar);
                cb.reset_work(streams);
                sync_both(streams);
                run_eager_chain(p_t, be, cb, streams, skew_dev, skew_dev >= 0 ? &skew : nullptr, d_skew_sink);
                sync_both(streams);
                watchdog.end();
                cb.download_work_bytes(out, streams);
                diffs += count_byte_elem_diffs(out[0], ref[0], cb.elem_bytes, "tagged_dev0_vs_stock", true);
                diffs += count_byte_elem_diffs(out[1], ref[0], cb.elem_bytes, "tagged_dev1_vs_stock", true);
            }
        }
        std::printf("UNIT tagged count %d chains 8,3 skew none,dev0,dev1 bitdiff %llu\n", count, (unsigned long long) diffs);
        std::fflush(stdout);
        total += diffs;
    }

    // Interleave (review t5 r0 #1): one tagged pipeline whose small F32 ARs stay on the stock F32 wire
    // (BF16_THRESHOLD 4096 B: 5 values = 20 B -> stock F32 kernel; 20,480 values -> tagged) and an async
    // TS_AR_POOL=3 tagged pipeline (review #7); chains alternate small and large ARs on the same slot ring
    // with skew on either card; every output is compared to the stock reference of the same chain.
    for (int variant = 0; variant < 2; ++variant) {
        set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", variant == 0 ? "4096" : "1");
        set_env_var("GGML_CUDA_TS_AR_POOL", variant == 0 ? "0" : "3");
        set_env_var("GGML_CUDA_AR_Q8", "0");
        set_env_var("GGML_CUDA_AR_TAGGED", "1");
        ggml_cuda_ar_pipeline * p_x = ggml_cuda_ar_pipeline_init(devs, 2);
        set_env_var("GGML_CUDA_AR_TAGGED", "0");
        ggml_cuda_ar_pipeline * p_r = ggml_cuda_ar_pipeline_init(devs, 2);
        set_env_var("GGML_CUDA_AR_TAGGED", nullptr);
        set_env_var("GGML_CUDA_TS_AR_POOL", nullptr);
        if (!p_x || !p_r) {
            std::fprintf(stderr, "FAIL: tagged interleave pipeline init failed\n");
            ggml_cuda_ar_pipeline_free(p_x);
            ggml_cuda_ar_pipeline_free(p_r);
            total += 1;
            continue;
        }
        uint64_t diffs = 0;
        ChainBuffers small(be, 3, 5, GGML_TYPE_F32), large(be, 3, 20480, GGML_TYPE_F32);
        fill_typed_batch(small, streams, 0x7a680000u ^ (uint32_t) variant);
        fill_typed_batch(large, streams, 0x7a690000u ^ (uint32_t) variant);
        std::vector<uint8_t> ref_s[2], ref_l[2], out_s[2], out_l[2];
        small.reset_work(streams); large.reset_work(streams); sync_both(streams);
        run_eager_chain(p_r, be, small, streams, -1, nullptr, d_skew_sink);
        run_eager_chain(p_r, be, large, streams, -1, nullptr, d_skew_sink);
        sync_both(streams);
        small.download_work_bytes(ref_s, streams); large.download_work_bytes(ref_l, streams);
        for (int round = 0; round < 6; ++round) {
            const int skew_dev = round % 3 - 1;
            std::vector<uint64_t> skew(3, 0);
            for (auto & c : skew) {
                c = (rng() % 500) * cycles_per_us[skew_dev > 0 ? 1 : 0];
            }
            small.reset_work(streams); large.reset_work(streams); sync_both(streams);
            watchdog.begin("T_interleave", variant == 0 ? "F32wire+tagged" : "pool3_tagged", 6);
            run_eager_chain(p_x, be, small, streams, skew_dev, skew_dev >= 0 ? &skew : nullptr, d_skew_sink);
            run_eager_chain(p_x, be, large, streams, skew_dev, skew_dev >= 0 ? &skew : nullptr, d_skew_sink);
            sync_both(streams);
            watchdog.end();
            small.download_work_bytes(out_s, streams); large.download_work_bytes(out_l, streams);
            for (int d = 0; d < 2; ++d) {
                diffs += count_byte_elem_diffs(out_s[d], ref_s[0], small.elem_bytes, "interleave_small", round == 0);
                diffs += count_byte_elem_diffs(out_l[d], ref_l[0], large.elem_bytes, "interleave_large", round == 0);
            }
        }
        std::printf("UNIT tagged %s rounds 6 bitdiff %llu\n", variant == 0 ? "interleave_f32wire_stock+tagged" : "async_pool3", (unsigned long long) diffs);
        std::fflush(stdout);
        total += diffs;
        ggml_cuda_ar_pipeline_free(p_x);
        ggml_cuda_ar_pipeline_free(p_r);
    }
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "1");
    struct BenchCase { const char * name; int count; int n_ar; };
    const BenchCase bc[] = { { "20KiB", 5120, 120 }, { "80KiB", 20480, 112 } };
    for (const auto & b : bc) {
        ChainBuffers cb(be, b.n_ar, b.count, GGML_TYPE_F32);
        fill_typed_batch(cb, streams, 0x7a670000u ^ (uint32_t) b.count);
        double us[2] = { 0.0, 0.0 };
        for (int it = 0; it < timing_iters + 1; ++it) {
            for (int j = 0; j < 2; ++j) {   // order S T, T S, S T ... (ABBA across iterations); iteration 0 = warm-up
                const int arm = (it & 1) ? 1 - j : j;
                ggml_cuda_ar_pipeline * p = arm == 0 ? p_s : p_t;
                cb.reset_work(streams);
                sync_both(streams);
                watchdog.begin(arm == 0 ? "S_bench" : "T_bench", b.name, b.n_ar);
                const auto t0 = std::chrono::steady_clock::now();
                run_eager_chain(p, be, cb, streams, -1, nullptr, d_skew_sink);
                sync_both(streams);
                const auto t1 = std::chrono::steady_clock::now();
                watchdog.end();
                if (it > 0) {
                    us[arm] += std::chrono::duration<double, std::micro>(t1 - t0).count();
                }
            }
        }
        const double s_us = us[0] / timing_iters / b.n_ar, t_us = us[1] / timing_iters / b.n_ar;
        std::printf("ARBENCH TAGGED %s n %d stock_per_ar_us %.2f tagged_per_ar_us %.2f tagged_vs_stock %.3fx iters %d\n",
                    b.name, b.n_ar, s_us, t_us, t_us > 0.0 ? s_us / t_us : 0.0, timing_iters);
        std::fflush(stdout);
    }
    ggml_cuda_ar_pipeline_free(p_t);
    ggml_cuda_ar_pipeline_free(p_s);
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_LOCKSTEP", nullptr);
    set_env_var("GGML_CUDA_AR_Q8", nullptr);
    set_env_var("GGML_CUDA_AR_P2P", nullptr);
    return total;
}

static double elem_to_f64(ggml_type type, const uint8_t * ptr, size_t idx) {
    if (type == GGML_TYPE_F32) {
        float v = 0.0f;
        std::memcpy(&v, ptr + idx * sizeof(float), sizeof(float));
        return static_cast<double>(v);
    } else if (type == GGML_TYPE_F16) {
        ggml_fp16_t v = 0;
        std::memcpy(&v, ptr + idx * sizeof(ggml_fp16_t), sizeof(ggml_fp16_t));
        return static_cast<double>(ggml_fp16_to_fp32(v));
    } else {
        ggml_bf16_t v{};
        std::memcpy(&v, ptr + idx * sizeof(ggml_bf16_t), sizeof(ggml_bf16_t));
        return static_cast<double>(ggml_bf16_to_fp32(v));
    }
}

// Verify block-32 Q8_0 SoA AllReduce (GGML_CUDA_AR_Q8=1):
//   - strict bitdiff == 0 between GPU0 and GPU1 across stock chunked, lockstep,
//     CUDA graph replay, copy-engine, multi-chunk, F32/F16/BF16, odd counts,
//     inactive shard zeroing, and ~350 us injected skew;
//   - normalized RMSE vs exact FP64 sum <= 0.015;
//   - per-AR latency microbench vs stock BF16 wire on 20 KiB and 80 KiB.
static uint64_t test_wire_q8(
        ggml_backend_t be[2],
        cudaStream_t   streams[2],
        HangWatchdog & watchdog,
        int            timing_iters,
        const uint64_t cycles_per_us[2],
        uint64_t     * d_skew_sink[2]) {
    const int devs[2] = { 0, 1 };
    uint64_t total_diffs = 0;

    struct Q8Case {
        const char * name;
        ggml_type    type;
        int          count;
        const char * copy_thresh;
    };
    const Q8Case cases[] = {
        { "F32_20KiB",      GGML_TYPE_F32,  5120,    "1048576" },
        { "F32_80KiB",      GGML_TYPE_F32,  20480,   "1048576" },
        { "F32_odd4099",    GGML_TYPE_F32,  4099,    "1048576" },
        { "F32_tail31",     GGML_TYPE_F32,  31,      "0"       },
        { "F16_odd5117",    GGML_TYPE_F16,  5117,    "1048576" },
        { "BF16_odd5117",   GGML_TYPE_BF16, 5117,    "1048576" },
        { "F32_multichunk", GGML_TYPE_F32,  1100000, "8388608" },
        { "F32_ce_1536K",   GGML_TYPE_F32,  393216,  "65536"   },
        { "F16_ce_1536K",   GGML_TYPE_F16,  393216,  "65536"   },
        { "BF16_ce_1536K",  GGML_TYPE_BF16, 393216,  "65536"   },
        { "F32_ce_odd",     GGML_TYPE_F32,  393217,  "65536"   }, // copy-engine path with a padded tail block
    };

    for (const auto & qc : cases) {
        for (int ls = 0; ls < 2; ++ls) {
            const bool is_ce = std::atoi(qc.copy_thresh) > 0 && std::atoi(qc.copy_thresh) < (int) ((size_t) qc.count * 2);
            if (ls == 1 && (is_ce || qc.count > 1000000)) {
                continue;
            }
            set_env_var("GGML_CUDA_AR_P2P", "0");
            set_env_var("GGML_CUDA_AR_Q8", "1");
            set_env_var("GGML_CUDA_AR_Q8_THRESHOLD", "16");
            set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", qc.copy_thresh);
            set_env_var("GGML_CUDA_TS_AR_POOL", nullptr);
            set_env_var("GGML_CUDA_AR_LOCKSTEP", ls ? "1" : "0");
            ggml_cuda_ar_pipeline * p_q8 = ggml_cuda_ar_pipeline_init(devs, 2);
            if (!p_q8 || !ggml_cuda_ar_pipeline_is_q8(p_q8)) {
                std::fprintf(stderr, "FAIL: wire_q8 %s pipeline init failed\n", qc.name);
                return total_diffs + 1;
            }

            const int n_ar = (qc.count > 100000) ? 2 : 3;
            ChainBuffers cb(be, n_ar, qc.count, qc.type);
            fill_typed_batch(cb, streams, 0x88080000u ^ (uint32_t) (qc.count + ls * 13 + (int) qc.type));

            uint64_t diffs = 0;
            std::vector<uint8_t> out[2];
            watchdog.begin(ls ? "Q8_ls" : "Q8_stock", qc.name, n_ar);
            cb.reset_work(streams);
            sync_both(streams);
            std::vector<uint64_t> skew(n_ar, 0);
            skew[0] = 350u * cycles_per_us[1];
            run_eager_chain(p_q8, be, cb, streams, 1, &skew, d_skew_sink);
            sync_both(streams);
            watchdog.end();
            cb.download_work_bytes(out, streams);
            diffs += count_byte_elem_diffs(out[0], out[1], cb.elem_bytes, qc.name, true);

            double sq_err = 0.0, sq_ref = 0.0;
            const size_t total_elems = (size_t) n_ar * (size_t) qc.count;
            for (size_t i = 0; i < total_elems; ++i) {
                const double r0 = elem_to_f64(qc.type, cb.h_init[0].data(), i);
                const double r1 = elem_to_f64(qc.type, cb.h_init[1].data(), i);
                const double ex = r0 + r1;
                const double gt = elem_to_f64(qc.type, out[0].data(), i);
                const double d  = gt - ex;
                sq_err += d * d;
                sq_ref += ex * ex;
            }
            const double rel_rmse = sq_ref > 0.0 ? std::sqrt(sq_err / sq_ref) : 0.0;
            if (rel_rmse > 0.015) {
                std::fprintf(stderr, "FAIL: wire_q8 %s (ls=%d) rel_rmse=%.6f > 0.015\n", qc.name, ls, rel_rmse);
                diffs += 1;
            }

            if (ls == 1) {
                cudaGraph_t graphs[2] = {};
                cudaGraphExec_t execs[2] = {};
                capture_graph_chain(p_q8, be, cb, streams, -1, nullptr, d_skew_sink, graphs, execs);
                std::vector<uint8_t> gout[2];
                watchdog.begin("Q8_graph", qc.name, n_ar);
                cb.reset_work(streams);
                sync_both(streams);
                launch_graph_pair(execs, streams);
                sync_both(streams);
                ggml_cuda_ar_lockstep_note_graph_replay(p_q8, n_ar);
                watchdog.end();
                cb.download_work_bytes(gout, streams);
                diffs += count_byte_elem_diffs(gout[0], gout[1], cb.elem_bytes, "Q8_graph_sym", true);
                diffs += count_byte_elem_diffs(gout[0], out[0], cb.elem_bytes, "Q8_graph_vs_eager", true);
                for (int d = 0; d < 2; ++d) {
                    CUDA_CK(cudaSetDevice(d));
                    CUDA_CK(cudaGraphExecDestroy(execs[d]));
                    CUDA_CK(cudaGraphDestroy(graphs[d]));
                }
            }

            if (ls == 0 && n_ar == 3 && qc.count == 5120) {
                cb.reset_work(streams);
                sync_both(streams);
                cb.t[1][0]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                run_eager_chain(p_q8, be, cb, streams, -1, nullptr, d_skew_sink);
                sync_both(streams);
                cb.t[1][0]->flags |= GGML_TENSOR_FLAG_COMPUTE;
                std::vector<uint8_t> iout[2];
                cb.download_work_bytes(iout, streams);
                diffs += count_byte_elem_diffs(iout[0], iout[1], cb.elem_bytes, "Q8_inactive_sym", true);
            }

            total_diffs += diffs;
            std::printf("UNIT wire_q8 %s ls=%d rot32=%d bitdiff %llu rel_rmse %.5f\n",
                        qc.name, ls, ggml_cuda_ar_q8_rot_enabled() ? 1 : 0, (unsigned long long) diffs, rel_rmse);
            std::fflush(stdout);
            ggml_cuda_ar_pipeline_free(p_q8);
        }
    }

    struct BenchShape { const char * name; int count; int n_ar; int iters; };
    const BenchShape shapes[] = {
        { "20KiB", 5120, 120, timing_iters },
        { "80KiB", 20480, 112, timing_iters },
        { "4MiB",  1048576, 16, std::max(3, timing_iters / 4) },
        { "16MiB", 4194304, 8,  std::max(3, timing_iters / 5) },
    };
    for (const auto & bs : shapes) {
        ChainBuffers cb(be, bs.n_ar, bs.count, GGML_TYPE_F32);
        fill_typed_batch(cb, streams, 0x71800000u ^ (uint32_t) bs.count);

        set_env_var("GGML_CUDA_AR_P2P", "0");
        set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
        set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "1");
        set_env_var("GGML_CUDA_AR_Q8_THRESHOLD", "1024");
        set_env_var("GGML_CUDA_TS_AR_POOL", "0");

        set_env_var("GGML_CUDA_AR_Q8", "0");
        set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
        ggml_cuda_ar_pipeline * p_bf16 = ggml_cuda_ar_pipeline_init(devs, 2);

        set_env_var("GGML_CUDA_AR_Q8", "1");
        set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
        ggml_cuda_ar_pipeline * p_q8_stk = ggml_cuda_ar_pipeline_init(devs, 2);

        set_env_var("GGML_CUDA_AR_LOCKSTEP", "1");
        ggml_cuda_ar_pipeline * p_q8_ls = ggml_cuda_ar_pipeline_init(devs, 2);

        double us[3] = { 0.0, 0.0, 0.0 };
        ggml_cuda_ar_pipeline * ps[3] = { p_bf16, p_q8_stk, p_q8_ls };
        for (int it = 0; it < bs.iters + 1; ++it) {
            for (int arm = 0; arm < 3; ++arm) {
                cb.reset_work(streams);
                sync_both(streams);
                watchdog.begin("Q8_bench", bs.name, bs.n_ar);
                const auto t0 = std::chrono::steady_clock::now();
                run_eager_chain(ps[arm], be, cb, streams, -1, nullptr, d_skew_sink);
                sync_both(streams);
                const auto t1 = std::chrono::steady_clock::now();
                watchdog.end();
                if (it > 0) {
                    us[arm] += std::chrono::duration<double, std::micro>(t1 - t0).count();
                }
            }
        }
        const double bf16_us   = us[0] / bs.iters / bs.n_ar;
        const double q8_stk_us = us[1] / bs.iters / bs.n_ar;
        const double q8_ls_us  = us[2] / bs.iters / bs.n_ar;
        std::printf("ARBENCH WIRE_Q8 %s n %d bf16_us %.2f q8_stock_us %.2f q8_lockstep_us %.2f q8_vs_bf16 %.3fx\n",
                    bs.name, bs.n_ar, bf16_us, q8_stk_us, q8_ls_us, q8_stk_us > 0.0 ? bf16_us / q8_stk_us : 0.0);
        std::fflush(stdout);

        ggml_cuda_ar_pipeline_free(p_q8_ls);
        ggml_cuda_ar_pipeline_free(p_q8_stk);
        ggml_cuda_ar_pipeline_free(p_bf16);
    }

    set_env_var("GGML_CUDA_AR_Q8", nullptr);
    set_env_var("GGML_CUDA_AR_Q8_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_LOCKSTEP", nullptr);
    set_env_var("GGML_CUDA_AR_P2P", nullptr);
    return total_diffs;
}

// Verify TSPLIT-P2P-1STAGE when PCIe P2P / NVLink peer access is active on the pair.
static uint64_t test_p2p(
        ggml_backend_t be[2],
        cudaStream_t   streams[2],
        HangWatchdog & watchdog,
        int            timing_iters,
        const uint64_t cycles_per_us[2],
        uint64_t     * d_skew_sink[2],
        bool           can_p2p,
        bool           require_p2p) {
    const int devs[2] = { 0, 1 };

    if (!can_p2p) {
        set_env_var("GGML_CUDA_AR_P2P", "1");
        ggml_cuda_ar_pipeline * p_fb = ggml_cuda_ar_pipeline_init(devs, 2);
        set_env_var("GGML_CUDA_AR_P2P", nullptr);
        if (!p_fb || ggml_cuda_ar_pipeline_is_p2p(p_fb)) {
            std::fprintf(stderr, "FAIL: non-P2P fallback check failed (is_p2p=%d)\n",
                         p_fb ? (int) ggml_cuda_ar_pipeline_is_p2p(p_fb) : -1);
            ggml_cuda_ar_pipeline_free(p_fb);
            return 1;
        }
        ggml_cuda_ar_pipeline_free(p_fb);
        if (require_p2p) {
            std::fprintf(stderr, "FAIL: --p2p requested but cudaDeviceCanAccessPeer=0 on this host\n");
            return 1;
        }
        std::printf("SKIP P2P_1STAGE (cudaDeviceCanAccessPeer=0; auto fallback verified PASS)\n");
        std::fflush(stdout);
        return 0;
    }

    // cudaDeviceCanAccessPeer can report 1 while BAR1 P2P is blocked (IOMMU/ACS): the auto path's canary then
    // falls back to host staging, and forcing GGML_CUDA_AR_P2P=2 would abort. Probe the auto path first.
    {
        set_env_var("GGML_CUDA_AR_P2P", "1");
        ggml_cuda_ar_pipeline * p_auto = ggml_cuda_ar_pipeline_init(devs, 2);
        set_env_var("GGML_CUDA_AR_P2P", nullptr);
        const bool auto_p2p = p_auto && ggml_cuda_ar_pipeline_is_p2p(p_auto);
        ggml_cuda_ar_pipeline_free(p_auto);
        if (!p_auto) {
            std::fprintf(stderr, "FAIL: auto P2P probe: pipeline init failed\n");
            return 1;
        }
        if (!auto_p2p) {
            if (require_p2p) {
                std::fprintf(stderr, "FAIL: --p2p requested but the P2P canary failed on this host (BAR1 P2P blocked)\n");
                return 1;
            }
            std::printf("SKIP P2P_1STAGE (canAccessPeer=1 but P2P canary failed; auto fallback verified PASS)\n");
            std::fflush(stdout);
            return 0;
        }
    }

    uint64_t total_diffs = 0;

    for (int use_q8 = 0; use_q8 < 2; ++use_q8) {
        set_env_var("GGML_CUDA_AR_P2P", "2");
        set_env_var("GGML_CUDA_AR_Q8", use_q8 ? "1" : "0");
        set_env_var("GGML_CUDA_AR_Q8_THRESHOLD", "16");
        set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", use_q8 ? "0" : "1");
        set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
        set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
        ggml_cuda_ar_pipeline * p_p2p = ggml_cuda_ar_pipeline_init(devs, 2);
        if (!p_p2p || !ggml_cuda_ar_pipeline_is_p2p(p_p2p)) {
            std::fprintf(stderr, "FAIL: P2P init failed (use_q8=%d)\n", use_q8);
            return total_diffs + 1;
        }
        // Audit P2P scratch budget: with full ReBAR (BAR1 >= VRAM enforced by platform gates),
        // default P2P-owned scratch (3 MiB dev_stage + 32 MiB dev_send + 32 MiB peer-copy share of dev_tmp + metadata)
        // must stay <= 68 MiB/GPU, and GGML_CUDA_AR_P2P_COPY_MAX_BYTES=1048576 must still clamp it <= 6 MiB/GPU.
        const size_t p2p_vram = ggml_cuda_ar_pipeline_p2p_vram_bytes(p_p2p);
        if (p2p_vram == 0 || p2p_vram > (68u * 1024u * 1024u)) {
            std::fprintf(stderr, "FAIL: P2P BAR1 scratch budget exceeded (%zu bytes > 68 MiB)\n", p2p_vram);
            ggml_cuda_ar_pipeline_free(p_p2p);
            set_env_var("GGML_CUDA_AR_P2P", nullptr);
            set_env_var("GGML_CUDA_AR_Q8", nullptr);
            return total_diffs + 1;
        }
        std::printf("UNIT p2p_bar1_budget_%s vram_bytes %zu (<=68MiB PASS)\n", use_q8 ? "q8" : "bf16", p2p_vram);
        if (use_q8 == 0) {
            set_env_var("GGML_CUDA_AR_P2P_COPY_MAX_BYTES", "1048576");
            ggml_cuda_ar_pipeline * p_cap = ggml_cuda_ar_pipeline_init(devs, 2);
            set_env_var("GGML_CUDA_AR_P2P_COPY_MAX_BYTES", nullptr);
            const size_t cap_vram = p_cap ? ggml_cuda_ar_pipeline_p2p_vram_bytes(p_cap) : 0;
            ggml_cuda_ar_pipeline_free(p_cap);
            if (cap_vram == 0 || cap_vram > (6u * 1024u * 1024u)) {
                std::fprintf(stderr, "FAIL: P2P capped scratch budget exceeded (%zu bytes > 6 MiB)\n", cap_vram);
                ggml_cuda_ar_pipeline_free(p_p2p);
                set_env_var("GGML_CUDA_AR_P2P", nullptr);
                set_env_var("GGML_CUDA_AR_Q8", nullptr);
                return total_diffs + 1;
            }
            std::printf("UNIT p2p_bar1_budget_cap1m vram_bytes %zu (<=6MiB PASS)\n", cap_vram);
        }

        set_env_var("GGML_CUDA_AR_P2P", "0");
        set_env_var("GGML_CUDA_AR_Q8", use_q8 ? "1" : "0");
        set_env_var("GGML_CUDA_AR_Q8_THRESHOLD", "16");
        set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", use_q8 ? "0" : "1");
        set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
        set_env_var("GGML_CUDA_TS_AR_POOL", "0");
        ggml_cuda_ar_pipeline * p_ref = ggml_cuda_ar_pipeline_init(devs, 2);

        for (int n_ar : { 120, 113, 3 }) {
            ChainBuffers cb(be, n_ar, 5120, GGML_TYPE_F32);
            fill_full_range(cb, streams, 0x99200000u ^ (uint32_t) (n_ar + use_q8 * 7));
            std::vector<float> ref[2], out[2];

            cb.reset_work(streams);
            sync_both(streams);
            run_eager_chain(p_ref, be, cb, streams, -1, nullptr, d_skew_sink);
            sync_both(streams);
            cb.download_work(ref, streams);

            std::vector<uint64_t> skew(n_ar, 0);
            for (int k = 0; k < n_ar; k += 7) {
                skew[k] = 450u * cycles_per_us[1];
            }
            watchdog.begin(use_q8 ? "P2P_Q8" : "P2P_BF16", "20KiB", n_ar);
            cb.reset_work(streams);
            sync_both(streams);
            run_eager_chain(p_p2p, be, cb, streams, 1, &skew, d_skew_sink);
            sync_both(streams);
            watchdog.end();
            cb.download_work(out, streams);

            uint64_t d = 0;
            d += count_bitdiffs(out[0], out[1], "P2P_sym", true);
            d += count_bitdiffs(out[0], ref[0], "P2P_vs_SysRAM", true);
            total_diffs += d;
            std::printf("UNIT p2p_eager_%s n %d bitdiff %llu\n", use_q8 ? "q8" : "bf16", n_ar, (unsigned long long) d);
        }

        // Verify inactive shard zeroing across both native P2P copy-engine and Q8 wire paths.
        {
            ChainBuffers cb_inact(be, 1, 1048576, use_q8 ? GGML_TYPE_F32 : GGML_TYPE_BF16);
            fill_typed_batch(cb_inact, streams, 0x99290001u ^ (uint32_t) use_q8);
            cb_inact.t[1][0]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;

            std::vector<float> ref_f[2], out_f[2];
            std::vector<uint8_t> ref_b[2], out_b[2];
            cb_inact.reset_work(streams); sync_both(streams);
            run_eager_chain(p_ref, be, cb_inact, streams, -1, nullptr, d_skew_sink);
            sync_both(streams);
            if (use_q8) { cb_inact.download_work(ref_f, streams); } else { cb_inact.download_work_bytes(ref_b, streams); }

            cb_inact.reset_work(streams); sync_both(streams);
            run_eager_chain(p_p2p, be, cb_inact, streams, -1, nullptr, d_skew_sink);
            sync_both(streams);
            if (use_q8) { cb_inact.download_work(out_f, streams); } else { cb_inact.download_work_bytes(out_b, streams); }

            uint64_t di = 0;
            if (use_q8) {
                di += count_bitdiffs(out_f[0], out_f[1], "P2P_inactive_sym", true);
                di += count_bitdiffs(out_f[0], ref_f[0], "P2P_inactive_vs_ref", true);
            } else {
                di += count_byte_elem_diffs(out_b[0], out_b[1], sizeof(ggml_bf16_t), "P2P_inactive_bf16_sym", true);
                di += count_byte_elem_diffs(out_b[0], ref_b[0], sizeof(ggml_bf16_t), "P2P_inactive_bf16_vs_ref", true);
            }
            total_diffs += di;
            std::printf("UNIT p2p_inactive_%s bitdiff %llu\n", use_q8 ? "q8" : "bf16", (unsigned long long) di);
        }

        set_env_var("GGML_CUDA_AR_P2P", "2");
        set_env_var("GGML_CUDA_AR_LOCKSTEP", "1");
        set_env_var("GGML_CUDA_TS_AR_POOL", "0");
        ggml_cuda_ar_pipeline * p_p2p_ls = ggml_cuda_ar_pipeline_init(devs, 2);
        {
            const int n_ar = 113;
            ChainBuffers cb_g(be, n_ar, 5120, GGML_TYPE_F32);
            ChainBuffers cb_ce(be, 1, 1048576, GGML_TYPE_F32);
            if (use_q8) {
                // Keep values inside normal Q8_0 FP16 scale range (~[-2, 2]) so scales never underflow to zero.
                fill_typed_batch(cb_g, streams, 0x99300001u ^ (uint32_t) use_q8);
                fill_typed_batch(cb_ce, streams, 0x99300002u ^ (uint32_t) use_q8);
            } else {
                fill_stress_batch(cb_g, streams, 0x99300001u ^ (uint32_t) use_q8);
                fill_stress_batch(cb_ce, streams, 0x99300002u ^ (uint32_t) use_q8);
            }

            std::vector<float> ref_g[2], ref_ce[2], out_g[2], out_ce[2];
            cb_g.reset_work(streams); cb_ce.reset_work(streams); sync_both(streams);
            run_eager_chain(p_ref, be, cb_g, streams, -1, nullptr, d_skew_sink);
            run_eager_chain(p_ref, be, cb_ce, streams, -1, nullptr, d_skew_sink);
            sync_both(streams);
            cb_g.download_work(ref_g, streams); cb_ce.download_work(ref_ce, streams);

            ggml_cuda_ar_pipeline * graph_pipes[2] = { p_p2p, p_p2p_ls };
            const char * graph_names[2] = { "p2p_default", "p2p_lockstep" };
            for (int gp = 0; gp < 2; ++gp) {
                cudaGraph_t graphs[2] = {};
                cudaGraphExec_t execs[2] = {};
                capture_graph_chain(graph_pipes[gp], be, cb_g, streams, -1, nullptr, d_skew_sink, graphs, execs);

                watchdog.begin(graph_names[gp], "20K+1.5M", n_ar);
                cb_g.reset_work(streams); cb_ce.reset_work(streams); sync_both(streams);
                launch_graph_pair(execs, streams);
                ggml_cuda_ar_lockstep_note_graph_replay(graph_pipes[gp], n_ar);
                run_eager_chain(graph_pipes[gp], be, cb_ce, streams, -1, nullptr, d_skew_sink);
                sync_both(streams);
                watchdog.end();
                cb_g.download_work(out_g, streams); cb_ce.download_work(out_ce, streams);

                uint64_t dg = count_bitdiffs(out_g[0], out_g[1], "p2p_graph_sym", true) +
                              count_bitdiffs(out_g[0], ref_g[0], "p2p_graph_vs_ref", true) +
                              count_bitdiffs(out_ce[0], out_ce[1], "p2p_ce_sym", true) +
                              count_bitdiffs(out_ce[0], ref_ce[0], "p2p_ce_vs_ref", true);

                // 104 back-to-back un-synced P2P CUDA graph replays (zero race / zero deadlock).
                // On BF16 wire, replays r = 1..batch_r-1 round the previous FP32 sum back through
                // BF16 (round-to-nearest-even) before doubling, so model each replay on the host.
                if (!use_q8) {
                    const int p2p_reps = 104;
                    const int batch_r  = 52;
                    std::vector<float> exp_r(ref_g[0].size());
                    for (size_t idx = 0; idx < ref_g[0].size(); ++idx) {
                        float v = ref_g[0][idx];
                        for (int r = 1; r < batch_r; ++r) {
                            const float b = ggml_bf16_to_fp32(ggml_fp32_to_bf16(v));
                            v = b + b;
                        }
                        exp_r[idx] = v;
                    }
                    for (int rep_b = 0; rep_b < p2p_reps / batch_r; ++rep_b) {
                        watchdog.begin(graph_names[gp], "20K_rep104", n_ar);
                        cb_g.reset_work(streams);
                        sync_both(streams);
                        for (int r = 0; r < batch_r; ++r) {
                            launch_graph_pair(execs, streams);
                        }
                        sync_both(streams);
                        ggml_cuda_ar_lockstep_note_graph_replay(graph_pipes[gp], n_ar);
                        watchdog.end();
                        cb_g.download_work(out_g, streams);
                        dg += count_bitdiffs(out_g[0], out_g[1], "p2p_rep104_sym", rep_b == 0);
                        dg += count_bitdiffs(out_g[0], exp_r, "p2p_rep104_dev0", rep_b == 0);
                        dg += count_bitdiffs(out_g[1], exp_r, "p2p_rep104_dev1", rep_b == 0);
                    }
                }
                total_diffs += dg;
                std::printf("UNIT %s_%s n 113 bitdiff %llu\n", graph_names[gp], use_q8 ? "q8" : "bf16", (unsigned long long) dg);
                for (int d = 0; d < 2; ++d) {
                    CUDA_CK(cudaSetDevice(d));
                    CUDA_CK(cudaGraphExecDestroy(execs[d]));
                    CUDA_CK(cudaGraphDestroy(graphs[d]));
                }
            }
        }
        ggml_cuda_ar_pipeline_free(p_p2p_ls);
        ggml_cuda_ar_pipeline_free(p_ref);
        ggml_cuda_ar_pipeline_free(p_p2p);
    }

    struct BenchShape { const char * name; int count; int n_ar; };
    const BenchShape shapes[] = {
        { "20KiB", 5120, 120 },
        { "80KiB", 20480, 112 },
        { "4MiB",  1048576, 16 },
    };
    for (const auto & bs : shapes) {
        ChainBuffers cb(be, bs.n_ar, bs.count, GGML_TYPE_F32);
        fill_typed_batch(cb, streams, 0x99400000u ^ (uint32_t) bs.count);

        set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
        set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "1");
        set_env_var("GGML_CUDA_AR_Q8_THRESHOLD", "1024");
        set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
        set_env_var("GGML_CUDA_TS_AR_POOL", "0");

        set_env_var("GGML_CUDA_AR_P2P", "0");
        set_env_var("GGML_CUDA_AR_Q8", "0");
        ggml_cuda_ar_pipeline * p_sys = ggml_cuda_ar_pipeline_init(devs, 2);

        set_env_var("GGML_CUDA_AR_P2P", "2");
        set_env_var("GGML_CUDA_AR_Q8", "0");
        ggml_cuda_ar_pipeline * p_p2p_bf16 = ggml_cuda_ar_pipeline_init(devs, 2);

        set_env_var("GGML_CUDA_AR_P2P", "2");
        set_env_var("GGML_CUDA_AR_Q8", "1");
        ggml_cuda_ar_pipeline * p_p2p_q8 = ggml_cuda_ar_pipeline_init(devs, 2);

        ggml_cuda_ar_pipeline * ps[3] = { p_sys, p_p2p_bf16, p_p2p_q8 };
        double us[3] = { 0.0, 0.0, 0.0 };
        for (int it = 0; it < timing_iters + 1; ++it) {
            for (int arm = 0; arm < 3; ++arm) {
                cb.reset_work(streams);
                sync_both(streams);
                watchdog.begin("P2P_bench", bs.name, bs.n_ar);
                const auto t0 = std::chrono::steady_clock::now();
                run_eager_chain(ps[arm], be, cb, streams, -1, nullptr, d_skew_sink);
                sync_both(streams);
                const auto t1 = std::chrono::steady_clock::now();
                watchdog.end();
                if (it > 0) {
                    us[arm] += std::chrono::duration<double, std::micro>(t1 - t0).count();
                }
            }
        }
        const double sys_us = us[0] / timing_iters / bs.n_ar;
        const double p2p_us = us[1] / timing_iters / bs.n_ar;
        const double p2q_us = us[2] / timing_iters / bs.n_ar;
        std::printf("ARBENCH P2P %s n %d sysram_bf16_us %.2f p2p_bf16_us %.2f p2p_q8_us %.2f speedup_bf16 %.2fx speedup_q8 %.2fx\n",
                    bs.name, bs.n_ar, sys_us, p2p_us, p2q_us,
                    p2p_us > 0.0 ? sys_us / p2p_us : 0.0,
                    p2q_us > 0.0 ? sys_us / p2q_us : 0.0);
        std::fflush(stdout);

        ggml_cuda_ar_pipeline_free(p_p2p_q8);
        ggml_cuda_ar_pipeline_free(p_p2p_bf16);
        ggml_cuda_ar_pipeline_free(p_sys);
    }

    set_env_var("GGML_CUDA_AR_P2P", nullptr);
    set_env_var("GGML_CUDA_AR_Q8", nullptr);
    set_env_var("GGML_CUDA_AR_Q8_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_LOCKSTEP", nullptr);
    return total_diffs;
}

// ---------------------------------------------------------------------------
// Phase 2b-pivot Unit Tests: Compact 1.33x Tagged One-Way Push (GGML_CUDA_AR_TAG3=1)
// + Standalone Fused BF16 AR+ADD+RMSNorm*gamma (GGML_CUDA_AR_FUSE_NORM=1)
// across both mapped pinned host staging (P2P=0) and direct BAR1 P2P VRAM (P2P=1).
// ---------------------------------------------------------------------------

static void launch_skew(cudaStream_t stream, uint64_t delay_cycles, uint64_t * sink) {
    if (delay_cycles > 0) {
        k_skew_delay<<<1, 1, 0, stream>>>(delay_cycles, sink);
        CUDA_CK(cudaGetLastError());
    }
}

static std::vector<uint64_t> make_skew_cycles(int n_ar, uint64_t max_us, uint64_t cycles_per_us, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint64_t> dist(0, max_us);
    std::vector<uint64_t> out(n_ar, 0);
    for (int k = 0; k < n_ar; ++k) {
        out[k] = dist(rng) * cycles_per_us;
    }
    return out;
}

static void capture_lockstep_graph(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t          be[2],
        ChainBuffers          & cb,
        cudaStream_t            streams[2],
        cudaGraph_t             graphs[2],
        cudaGraphExec_t         execs[2]) {
    capture_graph_chain(p, be, cb, streams, -1, nullptr, nullptr, graphs, execs);
}

static uint64_t test_tag3_ar(
        ggml_backend_t be[2], cudaStream_t streams[2], HangWatchdog & watchdog,
        int timing_iters, const uint64_t cycles_per_us[2], uint64_t * d_skew_sink[2],
        bool hw_p2p_capable) {
    const int devs[2] = { 0, 1 };
    uint64_t total_diffs = 0;

    // Stock BF16-wire reference pipeline (TAG3=0, P2P=0, LOCKSTEP=0, BF16_THRESHOLD=1).
    set_env_var("GGML_CUDA_AR_P2P", "0");
    set_env_var("GGML_CUDA_AR_Q8", "0");
    set_env_var("GGML_CUDA_AR_TAGGED", "0");
    set_env_var("GGML_CUDA_AR_TAG3", "0");
    set_env_var("GGML_CUDA_AR_FUSE_NORM", "0");
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
    set_env_var("GGML_CUDA_TS_AR_POOL", "0");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "1");
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
    ggml_cuda_ar_pipeline * p_ref = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_ref || ggml_cuda_ar_pipeline_is_tag3(p_ref)) {
        std::fprintf(stderr, "FAIL: tag3_ar ref pipeline init\n");
        if (p_ref) { ggml_cuda_ar_pipeline_free(p_ref); }
        return 1;
    }

    const int n_modes = hw_p2p_capable ? 2 : 1;
    for (int mode = 0; mode < n_modes; ++mode) {
        const bool want_p2p = (mode == 1);
        const char * mname  = want_p2p ? "p2p" : "host";

        set_env_var("GGML_CUDA_AR_P2P", want_p2p ? "1" : "0");
        set_env_var("GGML_CUDA_AR_Q8", "0");
        set_env_var("GGML_CUDA_AR_TAGGED", "0");
        set_env_var("GGML_CUDA_AR_TAG3", "1");
        set_env_var("GGML_CUDA_AR_FUSE_NORM", "0");
        set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
        set_env_var("GGML_CUDA_TS_AR_POOL", "0");
        set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "1");
        set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
        set_env_var("GGML_CUDA_AR_TIMEOUT_MS", "30000");

        ggml_cuda_ar_pipeline * p_t3 = ggml_cuda_ar_pipeline_init(devs, 2);
        if (!p_t3 || !ggml_cuda_ar_pipeline_is_tag3(p_t3)) {
            std::fprintf(stderr, "FAIL: tag3_ar (%s) pipeline init failed\n", mname);
            if (p_t3) { ggml_cuda_ar_pipeline_free(p_t3); }
            total_diffs += 1;
            continue;
        }
        if (want_p2p && !ggml_cuda_ar_pipeline_is_p2p(p_t3)) {
            std::printf("SKIP tag3_ar_p2p (P2P canary declined; host fallback verified)\n");
            ggml_cuda_ar_pipeline_free(p_t3);
            continue;
        }

        ggml_cuda_ar_tag3_ar_reset_launch_count();
        ggml_cuda_ar_tag3_epoch_reset_reset_count();

        // 1. Eager bit-exactness across decode sizes (T=1,4,6,8 x H=2048,5120),
        //    odd/non-multiple-of-3/6 tails (1,2,3,4,5,6,7,11,4099), and multi-chunk (>98,304).
        const int test_counts[] = {
            1, 2, 3, 4, 5, 6, 7, 11, 4099,
            2048, 8192, 12288, 16384,
            5120, 20480, 30720, 40960,
            110000, // multi-chunk (> GGML_CUDA_AR_TAG3_MAX_CHUNK_ELEMS = 98,304)
        };
        uint64_t eager_diffs = 0;
        for (int ci = 0; ci < (int) (sizeof(test_counts) / sizeof(test_counts[0])); ++ci) {
            const int count = test_counts[ci];
            for (int n_ar : { 8, 3 }) {
                ChainBuffers cb(be, n_ar, count);
                fill_full_range(cb, streams, 20261210u + (uint32_t) (mode * 1000 + ci * 13 + n_ar));
                std::vector<float> ref_out[2], t3_out[2];

                watchdog.begin(mname, "tag3_eager", n_ar);
                cb.reset_work(streams);
                run_eager_chain(p_ref, be, cb, streams, -1, nullptr, nullptr);
                cb.download_work(ref_out, streams);

                // Test with no skew, dev0 skew, and dev1 skew (~500 us random).
                for (int sk = -1; sk <= 1; ++sk) {
                    std::vector<uint64_t> skew;
                    if (sk >= 0) {
                        skew = make_skew_cycles(n_ar, 500, cycles_per_us[sk], 0x7310u + (uint32_t) (ci * 7 + sk));
                    }
                    cb.reset_work(streams);
                    run_eager_chain(p_t3, be, cb, streams, sk, sk >= 0 ? &skew : nullptr, d_skew_sink);
                    cb.download_work(t3_out, streams);
                    eager_diffs += count_bitdiffs(t3_out[0], ref_out[0], "tag3_eager_g0", true);
                    eager_diffs += count_bitdiffs(t3_out[1], ref_out[1], "tag3_eager_g1", true);
                    eager_diffs += count_bitdiffs(t3_out[0], t3_out[1],  "tag3_eager_sym", true);
                }
                watchdog.end();
            }
        }
        const uint64_t launches = ggml_cuda_ar_tag3_ar_launch_count();
        if (launches == 0 || ggml_cuda_ar_pipeline_error(p_t3) != 0) {
            eager_diffs += 1;
        }
        std::printf("UNIT tag3_ar_eager_%s counts=%zu launches=%llu bitdiff %llu %s\n",
                    mname, sizeof(test_counts) / sizeof(test_counts[0]),
                    (unsigned long long) launches, (unsigned long long) eager_diffs,
                    eager_diffs == 0 ? "PASS" : "FAIL");
        std::fflush(stdout);
        total_diffs += eager_diffs;

        // 2. Inactive shard handling (!GGML_TENSOR_FLAG_COMPUTE on dev0 and dev1).
        {
            uint64_t inact_diffs = 0;
            ChainBuffers cb(be, 4, 5120);
            fill_full_range(cb, streams, 20261220u + (uint32_t) mode);
            for (int inactive_dev = 0; inactive_dev < 2; ++inactive_dev) {
                for (int k = 0; k < cb.n_ar; ++k) {
                    cb.t[0][k]->flags = (inactive_dev == 0) ? 0 : GGML_TENSOR_FLAG_COMPUTE;
                    cb.t[1][k]->flags = (inactive_dev == 1) ? 0 : GGML_TENSOR_FLAG_COMPUTE;
                }
                std::vector<float> ref_out[2], t3_out[2];
                watchdog.begin(mname, "tag3_inactive", cb.n_ar);
                cb.reset_work(streams);
                run_eager_chain(p_ref, be, cb, streams, -1, nullptr, nullptr);
                cb.download_work(ref_out, streams);
                cb.reset_work(streams);
                run_eager_chain(p_t3, be, cb, streams, -1, nullptr, nullptr);
                cb.download_work(t3_out, streams);
                watchdog.end();
                inact_diffs += count_bitdiffs(t3_out[0], ref_out[0], "tag3_inact_g0", true);
                inact_diffs += count_bitdiffs(t3_out[1], ref_out[1], "tag3_inact_g1", true);
                inact_diffs += count_bitdiffs(t3_out[0], t3_out[1],  "tag3_inact_sym", true);
            }
            std::printf("UNIT tag3_ar_inactive_%s bitdiff %llu %s\n",
                        mname, (unsigned long long) inact_diffs, inact_diffs == 0 ? "PASS" : "FAIL");
            total_diffs += inact_diffs;
        }

        // 3. CUDA graph capture + 104 replays (even n_ar=12 and odd n_ar=11) + eager<->graph mix.
        {
            uint64_t graph_diffs = 0;
            for (int n_ar : { 12, 11 }) {
                ChainBuffers cb(be, n_ar, 20480);
                fill_full_range(cb, streams, 20261230u + (uint32_t) (mode * 100 + n_ar));
                std::vector<float> ref_out[2], g_out[2];

                watchdog.begin(mname, "tag3_graph104", n_ar);
                cb.reset_work(streams);
                run_eager_chain(p_ref, be, cb, streams, -1, nullptr, nullptr);
                cb.download_work(ref_out, streams);

                cudaGraph_t     graphs[2] = { nullptr, nullptr };
                cudaGraphExec_t execs[2]  = { nullptr, nullptr };
                capture_lockstep_graph(p_t3, be, cb, streams, graphs, execs);

                for (int r = 0; r < 104; ++r) {
                    cb.reset_work(streams);
                    for (int d = 0; d < 2; ++d) {
                        CUDA_CK(cudaSetDevice(d));
                        CUDA_CK(cudaGraphLaunch(execs[d], streams[d]));
                    }
                    ggml_cuda_ar_lockstep_note_graph_replay(p_t3, n_ar);
                    if (r == 0 || r == 51 || r == 103) {
                        cb.download_work(g_out, streams);
                        graph_diffs += count_bitdiffs(g_out[0], ref_out[0], "tag3_g104_g0", true);
                        graph_diffs += count_bitdiffs(g_out[1], ref_out[1], "tag3_g104_g1", true);
                        graph_diffs += count_bitdiffs(g_out[0], g_out[1],   "tag3_g104_sym", true);
                    }
                    // Interleave zero-sync eager calls mid-stream to verify slot isolation.
                    if (r == 25 || r == 75) {
                        cb.reset_work(streams);
                        run_eager_chain(p_t3, be, cb, streams, -1, nullptr, nullptr);
                        cb.download_work(g_out, streams);
                        graph_diffs += count_bitdiffs(g_out[0], ref_out[0], "tag3_mix_g0", true);
                        graph_diffs += count_bitdiffs(g_out[0], g_out[1],   "tag3_mix_sym", true);
                    }
                }
                sync_both(streams);
                for (int d = 0; d < 2; ++d) {
                    CUDA_CK(cudaSetDevice(d));
                    CUDA_CK(cudaGraphExecDestroy(execs[d]));
                    CUDA_CK(cudaGraphDestroy(graphs[d]));
                }
                watchdog.end();
            }
            if (ggml_cuda_ar_pipeline_error(p_t3) != 0) {
                graph_diffs += 1;
            }
            std::printf("UNIT tag3_ar_graph104_%s bitdiff %llu %s\n",
                        mname, (unsigned long long) graph_diffs, graph_diffs == 0 ? "PASS" : "FAIL");
            std::fflush(stdout);
            total_diffs += graph_diffs;
        }

        // 4. 16-bit tag wrap (65535 -> 1) BOTH ways:
        //    (a) Matched negative & positive eager epoch-reset proof with POISONED stale tag 2:
        //        - Seed slots 1 & 2 with poison data at tag 2 across all 20,480 elems.
        //        - Run 2 small calls (5,120 elems) at tag 1 (overwriting ONLY low words):
        //            * Negative control (epoch_uses=0, no reset): high words keep poisoned tag 2.
        //            * Positive control (epoch_uses=EPOCH_LIMIT, reset fires): reset_slot zeroes
        //              the entire slot + counters before the small call writes tag 1 into low words.
        //        - Next call has counter=1 (next tag=2) and epoch_uses=1 (NO reset -> 1500 us GPU1
        //          skew is NOT drained!). Run 2 big calls (20,480 elems) on BOTH slots with 1500 us
        //          GPU1 skew: negative MUST observe stale poison (neg_diffs > 0); positive MUST
        //          have resets >= 2 and 0 bitdiff!
        //    (b) In-kernel 16-bit wrap (65535 -> 1) inside a captured CUDA graph (10 replays).
        {
            uint64_t wrap_diffs = 0;
            ChainBuffers cb_big(be, 2, 20480);
            ChainBuffers cb_sml(be, 2, 5120);
            fill_full_range(cb_big, streams, 20261240u + (uint32_t) mode);
            fill_full_range(cb_sml, streams, 20261241u + (uint32_t) mode);

            std::vector<float> ref_big[2], ref_sml[2], out_big[2], out_sml[2];
            watchdog.begin(mname, "tag3_wrap", 4);
            cb_big.reset_work(streams);
            run_eager_chain(p_ref, be, cb_big, streams, -1, nullptr, nullptr);
            cb_big.download_work(ref_big, streams);
            cb_sml.reset_work(streams);
            run_eager_chain(p_ref, be, cb_sml, streams, -1, nullptr, nullptr);
            cb_sml.download_work(ref_sml, streams);

            auto seed_poison_tag2 = [&]() {
                ChainBuffers cb_poison(be, 2, 20480);
                fill_full_range(cb_poison, streams, 0xDEAD0001u + (uint32_t) mode);
                // counter=1 -> next call on each slot writes tag 2 across all 20,480 elems.
                ggml_cuda_ar_tag3_set_wrap_test_state(p_t3, 1u, 0ull, /*clear_stage=*/ true);
                cb_poison.reset_work(streams);
                run_eager_chain(p_t3, be, cb_poison, streams, -1, nullptr, nullptr);
                sync_both(streams);
            };

            // (a1) Negative control: no reset -> small calls write tag 1 into low words only,
            //      leaving poisoned tag 2 in high words -> skewed big calls at tag 2 MUST corrupt GPU0.
            seed_poison_tag2();
            ggml_cuda_ar_tag3_set_wrap_test_state(p_t3, 0u, 0ull, /*clear_stage=*/ false);
            cb_sml.reset_work(streams);
            run_eager_chain(p_t3, be, cb_sml, streams, -1, nullptr, nullptr);
            sync_both(streams);
            // Both slots now have counter=1 (next tag=2) and epoch_uses=1 (no reset on big call).
            std::vector<uint64_t> skew_1500(2, 1500ull * cycles_per_us[1]);
            cb_big.reset_work(streams);
            run_eager_chain(p_t3, be, cb_big, streams, 1, &skew_1500, d_skew_sink);
            cb_big.download_work(out_big, streams);
            const uint64_t neg_diffs = count_bitdiffs(out_big[0], ref_big[0], "tag3_wrap_neg", false);
            if (neg_diffs == 0) {
                std::fprintf(stderr, "FAIL: tag3_ar_wrap_%s negative control failed to observe stale tag 2\n", mname);
                wrap_diffs += 1;
            }

            // (a2) Positive control: identical sequence except small calls start at EPOCH_LIMIT ->
            //      reset_slot clears both full slots + counters before small calls write tag 1;
            //      subsequent big calls run at counter=1, epoch_uses=1 (NO reset -> 1500 us skew
            //      takes full effect!) and MUST achieve 0 bitdiff!
            seed_poison_tag2();
            ggml_cuda_ar_tag3_epoch_reset_reset_count();
            ggml_cuda_ar_tag3_set_wrap_test_state(p_t3, 65535u, GGML_CUDA_AR_TAG3_EPOCH_LIMIT, /*clear_stage=*/ false);
            cb_sml.reset_work(streams);
            run_eager_chain(p_t3, be, cb_sml, streams, -1, nullptr, nullptr);
            cb_sml.download_work(out_sml, streams);
            wrap_diffs += count_bitdiffs(out_sml[0], ref_sml[0], "tag3_wrap_sml_g0", true);
            wrap_diffs += count_bitdiffs(out_sml[0], out_sml[1], "tag3_wrap_sml_sym", true);

            const uint64_t resets = ggml_cuda_ar_tag3_epoch_reset_count();
            if (resets < 2) {
                std::fprintf(stderr, "FAIL: tag3_ar_wrap_%s expected >=2 epoch resets, got %llu\n",
                             mname, (unsigned long long) resets);
                wrap_diffs += 1;
            }

            // Both slots now have counter=1 (next tag=2) and epoch_uses=1 (no reset -> skew preserved!).
            cb_big.reset_work(streams);
            run_eager_chain(p_t3, be, cb_big, streams, 1, &skew_1500, d_skew_sink);
            cb_big.download_work(out_big, streams);
            wrap_diffs += count_bitdiffs(out_big[0], ref_big[0], "tag3_wrap_pos_g0", true);
            wrap_diffs += count_bitdiffs(out_big[1], ref_big[1], "tag3_wrap_pos_g1", true);
            wrap_diffs += count_bitdiffs(out_big[0], out_big[1], "tag3_wrap_pos_sym", true);

            // (b) In-kernel 16-bit wrap (65533 -> 65534 -> 65535 -> 1 -> 2 ...) inside captured graph.
            ChainBuffers cb_g4(be, 4, 20480);
            fill_full_range(cb_g4, streams, 20261242u + (uint32_t) mode);
            std::vector<float> ref_g4[2], out_g4[2];
            cb_g4.reset_work(streams);
            run_eager_chain(p_ref, be, cb_g4, streams, -1, nullptr, nullptr);
            cb_g4.download_work(ref_g4, streams);

            ggml_cuda_ar_tag3_set_wrap_test_state(p_t3, 65533u, 0ull, /*clear_stage=*/ true);
            cudaGraph_t     graphs[2] = { nullptr, nullptr };
            cudaGraphExec_t execs[2]  = { nullptr, nullptr };
            capture_lockstep_graph(p_t3, be, cb_g4, streams, graphs, execs);
            for (int r = 0; r < 10; ++r) {
                cb_g4.reset_work(streams);
                for (int d = 0; d < 2; ++d) {
                    CUDA_CK(cudaSetDevice(d));
                    CUDA_CK(cudaGraphLaunch(execs[d], streams[d]));
                }
                ggml_cuda_ar_lockstep_note_graph_replay(p_t3, 4);
                cb_g4.download_work(out_g4, streams);
                wrap_diffs += count_bitdiffs(out_g4[0], ref_g4[0], "tag3_gwrap_g0", true);
                wrap_diffs += count_bitdiffs(out_g4[0], out_g4[1], "tag3_gwrap_sym", true);
            }
            for (int d = 0; d < 2; ++d) {
                CUDA_CK(cudaSetDevice(d));
                CUDA_CK(cudaGraphExecDestroy(execs[d]));
                CUDA_CK(cudaGraphDestroy(graphs[d]));
            }
            watchdog.end();
            std::printf("UNIT tag3_ar_wrap_%s neg_diffs=%llu epoch_resets=%llu bitdiff %llu %s\n",
                        mname, (unsigned long long) neg_diffs, (unsigned long long) resets,
                        (unsigned long long) wrap_diffs, wrap_diffs == 0 ? "PASS" : "FAIL");
            std::fflush(stdout);
            total_diffs += wrap_diffs;
        }

        // 5. Quick per-AR eager latency microbench vs stock BF16 wire at 20 / 80 / 160 KiB.
        const struct { const char * name; int count; int n_ar; } bcases[] = {
            { "20KiB",  5120,  112 },
            { "80KiB",  20480, 112 },
            { "160KiB", 40960, 112 },
        };
        for (const auto & bc : bcases) {
            ChainBuffers cb(be, bc.n_ar, bc.count);
            fill_full_range(cb, streams, 20261250u + (uint32_t) bc.count);
            auto time_eager = [&](ggml_cuda_ar_pipeline * pp) -> double {
                cb.reset_work(streams);
                run_eager_chain(pp, be, cb, streams, -1, nullptr, nullptr);
                sync_both(streams);
                std::vector<double> times;
                times.reserve(timing_iters);
                for (int it = 0; it < timing_iters; ++it) {
                    cb.reset_work(streams);
                    sync_both(streams);
                    const auto t0 = std::chrono::steady_clock::now();
                    run_eager_chain(pp, be, cb, streams, -1, nullptr, nullptr);
                    sync_both(streams);
                    const auto t1 = std::chrono::steady_clock::now();
                    times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / (double) bc.n_ar);
                }
                std::sort(times.begin(), times.end());
                return times[times.size() / 2];
            };
            watchdog.begin(mname, bc.name, bc.n_ar);
            const double ref_us = time_eager(p_ref);
            const double t3_us  = time_eager(p_t3);
            watchdog.end();
            std::printf("ARBENCH TAG3_LIVE_%s %s n %d stock_bf16_us %.2f tag3_us %.2f speedup %.2fx\n",
                        mname, bc.name, bc.n_ar, ref_us, t3_us, t3_us > 0.0 ? ref_us / t3_us : 0.0);
            std::fflush(stdout);
        }

        ggml_cuda_ar_pipeline_free(p_t3);
    }

    ggml_cuda_ar_pipeline_free(p_ref);
    set_env_var("GGML_CUDA_AR_P2P", nullptr);
    set_env_var("GGML_CUDA_AR_Q8", nullptr);
    set_env_var("GGML_CUDA_AR_TAGGED", nullptr);
    set_env_var("GGML_CUDA_AR_TAG3", nullptr);
    set_env_var("GGML_CUDA_AR_FUSE_NORM", nullptr);
    set_env_var("GGML_CUDA_AR_LOCKSTEP", nullptr);
    set_env_var("GGML_CUDA_TS_AR_POOL", nullptr);
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_TIMEOUT_MS", nullptr);
    return total_diffs;
}

static uint64_t test_fuse_norm_and_tag3(
        ggml_backend_t be[2], cudaStream_t streams[2], HangWatchdog & watchdog,
        const uint64_t cycles_per_us[2], uint64_t * d_skew_sink[2],
        bool hw_p2p_capable) {
    const int devs[2] = { 0, 1 };
    uint64_t total_diffs = 0;

    // Stock BF16-wire reference pipeline for unfused AR -> ADD -> RMS_NORM -> MUL.
    set_env_var("GGML_CUDA_AR_P2P", "0");
    set_env_var("GGML_CUDA_AR_Q8", "0");
    set_env_var("GGML_CUDA_AR_TAGGED", "0");
    set_env_var("GGML_CUDA_AR_TAG3", "0");
    set_env_var("GGML_CUDA_AR_FUSE_NORM", "0");
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
    set_env_var("GGML_CUDA_TS_AR_POOL", "0");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "1");
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
    set_env_var("GGML_CUDA_RMS_NORM_VEC", "0");
    ggml_cuda_ar_pipeline * p_ref = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_ref) {
        std::fprintf(stderr, "FAIL: fuse_norm ref pipeline init\n");
        return 1;
    }

    // Run real ggml-cuda unfused AR -> ADD -> RMS_NORM -> MUL reference on GPU0/GPU1.
    auto run_unfused_ref = [&](int T, int H, float eps,
                               const std::vector<float> h_p[2],
                               const std::vector<float> & h_x,
                               const std::vector<float> & h_g,
                               std::vector<float> & ref_r,
                               std::vector<float> & ref_m) {
        const size_t ne = (size_t) T * (size_t) H;
        ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx[2] = { ggml_init(ip), ggml_init(ip) };
        ggml_tensor  * tp[2], * tx[2], * tg[2], * tr[2], * tn[2], * tm[2];
        ggml_backend_buffer_t bufs[2];
        for (int d = 0; d < 2; ++d) {
            tp[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, T);
            tp[d]->flags |= GGML_TENSOR_FLAG_COMPUTE;
            tx[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, T);
            tg[d] = ggml_new_tensor_1d(ctx[d], GGML_TYPE_F32, H);
            tr[d] = ggml_add(ctx[d], tx[d], tp[d]);
            tn[d] = ggml_rms_norm(ctx[d], tr[d], eps);
            tm[d] = ggml_mul(ctx[d], tn[d], tg[d]);
            bufs[d] = ggml_backend_alloc_ctx_tensors(ctx[d], be[d]);
            ggml_backend_tensor_set(tp[d], h_p[d].data(), 0, ne * sizeof(float));
            ggml_backend_tensor_set(tx[d], h_x.data(),    0, ne * sizeof(float));
            ggml_backend_tensor_set(tg[d], h_g.data(),    0, (size_t) H * sizeof(float));
        }
        sync_both(streams);
        GGML_ASSERT(ggml_cuda_ar_allreduce(p_ref, be, tp));
        for (int d = 0; d < 2; ++d) {
            ggml_cgraph * gf = ggml_new_graph(ctx[d]);
            ggml_build_forward_expand(gf, tm[d]);
            GGML_ASSERT(ggml_backend_graph_compute(be[d], gf) == GGML_STATUS_SUCCESS);
        }
        sync_both(streams);
        ref_r.resize(ne);
        ref_m.resize(ne);
        ggml_backend_tensor_get(tr[0], ref_r.data(), 0, ne * sizeof(float));
        ggml_backend_tensor_get(tm[0], ref_m.data(), 0, ne * sizeof(float));
        for (int d = 0; d < 2; ++d) {
            ggml_backend_buffer_free(bufs[d]);
            ggml_free(ctx[d]);
        }
    };

    struct FnArm {
        const char * name;
        const char * tag3_env;
        const char * p2p_env;
        bool         expect_tag3;
        bool         want_p2p;
    };
    std::vector<FnArm> arms = {
        { "untagged_host", "0", "0", false, false },
        { "tag3_host",     "1", "0", true,  false },
    };
    if (hw_p2p_capable) {
        arms.push_back({ "tag3_p2p", "1", "1", true, true });
    }

    enum AliasMode { ALIAS_DISJOINT = 0, ALIAS_RES_EQ_P, ALIAS_RES_EQ_X, ALIAS_NORM_EQ_P, ALIAS_NORM_EQ_X };
    auto alias_name = [](AliasMode m) -> const char * {
        switch (m) {
            case ALIAS_DISJOINT:  return "disjoint";
            case ALIAS_RES_EQ_P:  return "res_eq_partial";
            case ALIAS_RES_EQ_X:  return "res_eq_resid";
            case ALIAS_NORM_EQ_P: return "norm_eq_partial";
            case ALIAS_NORM_EQ_X: return "norm_eq_resid";
        }
        return "?";
    };

    for (const auto & arm : arms) {
        set_env_var("GGML_CUDA_AR_P2P", arm.p2p_env);
        set_env_var("GGML_CUDA_AR_Q8", "0");
        set_env_var("GGML_CUDA_AR_TAGGED", "0");
        set_env_var("GGML_CUDA_AR_TAG3", arm.tag3_env);
        set_env_var("GGML_CUDA_AR_FUSE_NORM", "1");
        set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
        set_env_var("GGML_CUDA_TS_AR_POOL", "0");
        set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "1");
        set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
        set_env_var("GGML_CUDA_AR_TIMEOUT_MS", "30000");

        ggml_cuda_ar_pipeline * p_fn = ggml_cuda_ar_pipeline_init(devs, 2);
        if (!p_fn || !ggml_cuda_ar_pipeline_is_fuse_norm(p_fn)) {
            std::fprintf(stderr, "FAIL: fuse_norm (%s) pipeline init failed\n", arm.name);
            if (p_fn) { ggml_cuda_ar_pipeline_free(p_fn); }
            total_diffs += 1;
            continue;
        }
        if (arm.want_p2p && !ggml_cuda_ar_pipeline_is_p2p(p_fn)) {
            std::printf("SKIP fuse_norm_%s (P2P canary declined)\n", arm.name);
            ggml_cuda_ar_pipeline_free(p_fn);
            continue;
        }
        if (arm.expect_tag3 && !ggml_cuda_ar_pipeline_is_tag3(p_fn)) {
            std::fprintf(stderr, "FAIL: fuse_norm (%s) tag3 not active\n", arm.name);
            ggml_cuda_ar_pipeline_free(p_fn);
            total_diffs += 1;
            continue;
        }

        ggml_cuda_ar_fuse_norm_reset_launch_count();
        ggml_cuda_ar_tag3_fn_reset_launch_count();

        // 1. Eager parity across T=1,4,6,8 x H=2048,5120, odd widths (1,5,6,7,512,1030), and all 4 alias modes.
        struct FnCase { int T; int H; AliasMode alias; };
        const FnCase cases[] = {
            { 1, 2048, ALIAS_DISJOINT },
            { 4, 2048, ALIAS_DISJOINT },
            { 6, 2048, ALIAS_DISJOINT },
            { 8, 2048, ALIAS_DISJOINT },
            { 1, 5120, ALIAS_DISJOINT },
            { 4, 5120, ALIAS_DISJOINT },
            { 6, 5120, ALIAS_DISJOINT },
            { 8, 5120, ALIAS_DISJOINT },
            { 2, 1,    ALIAS_DISJOINT },
            { 2, 5,    ALIAS_DISJOINT },
            { 2, 6,    ALIAS_DISJOINT },
            { 2, 7,    ALIAS_DISJOINT },
            { 2, 512,  ALIAS_DISJOINT },
            { 3, 1030, ALIAS_DISJOINT },
            { 4, 5120, ALIAS_RES_EQ_P },
            { 4, 5120, ALIAS_RES_EQ_X },
            { 4, 5120, ALIAS_NORM_EQ_P },
            { 4, 5120, ALIAS_NORM_EQ_X },
        };

        const float eps = 1e-6f;
        uint64_t arm_diffs = 0;

        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const auto & tc = cases[ci];
            const size_t ne = (size_t) tc.T * (size_t) tc.H;
            std::mt19937 rng(0x51500000u + (uint32_t) (ci * 97 + tc.T * 13 + tc.H));
            std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
            std::uniform_real_distribution<float> gdist(0.5f, 1.5f);
            std::vector<float> h_p[2] = { std::vector<float>(ne), std::vector<float>(ne) };
            std::vector<float> h_x(ne), h_g(tc.H);
            for (size_t k = 0; k < ne; ++k) {
                h_p[0][k] = dist(rng);
                h_p[1][k] = dist(rng);
                h_x[k]    = dist(rng);
            }
            for (int c = 0; c < tc.H; ++c) { h_g[c] = gdist(rng); }

            std::vector<float> ref_r, ref_m;
            run_unfused_ref(tc.T, tc.H, eps, h_p, h_x, h_g, ref_r, ref_m);

            ggml_init_params ip = { 32 * ggml_tensor_overhead(), nullptr, true };
            ggml_context * ctx[2] = { ggml_init(ip), ggml_init(ip) };
            ggml_tensor * tp[2], * tx[2], * tr[2], * tn[2], * tg[2], * tm[2];
            ggml_backend_buffer_t bufs[2];
            for (int d = 0; d < 2; ++d) {
                tp[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, tc.H, tc.T);
                tp[d]->flags |= GGML_TENSOR_FLAG_COMPUTE;
                tx[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, tc.H, tc.T);
                tg[d] = ggml_new_tensor_1d(ctx[d], GGML_TYPE_F32, tc.H);
                tr[d] = (tc.alias == ALIAS_RES_EQ_P)  ? tp[d] :
                        (tc.alias == ALIAS_RES_EQ_X)  ? tx[d] : ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, tc.H, tc.T);
                tn[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, tc.H, tc.T);
                memcpy(tn[d]->op_params, &eps, sizeof(float));
                tm[d] = (tc.alias == ALIAS_NORM_EQ_P) ? tp[d] :
                        (tc.alias == ALIAS_NORM_EQ_X) ? tx[d] : ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, tc.H, tc.T);
                bufs[d] = ggml_backend_alloc_ctx_tensors(ctx[d], be[d]);
                ggml_backend_tensor_set(tp[d], h_p[d].data(), 0, ne * sizeof(float));
                ggml_backend_tensor_set(tx[d], h_x.data(),    0, ne * sizeof(float));
                ggml_backend_tensor_set(tg[d], h_g.data(),    0, (size_t) tc.H * sizeof(float));
            }
            sync_both(streams);

            // Inject skew on GPU1 for half the cases to verify tag/arrival synchronization.
            if ((ci & 1u) != 0u) {
                CUDA_CK(cudaSetDevice(1));
                launch_skew(streams[1], 300ull * cycles_per_us[1], d_skew_sink[1]);
            }

            watchdog.begin(arm.name, "fuse_norm", tc.T);
            const bool ok = ggml_cuda_ar_allreduce_add_rms_norm(p_fn, be, tp, tx, tr, tn, tg, tm);
            sync_both(streams);
            watchdog.end();

            std::vector<float> out_r[2], out_m[2];
            for (int d = 0; d < 2; ++d) {
                out_r[d].resize(ne);
                out_m[d].resize(ne);
                ggml_backend_tensor_get(tr[d], out_r[d].data(), 0, ne * sizeof(float));
                ggml_backend_tensor_get(tm[d], out_m[d].data(), 0, ne * sizeof(float));
                ggml_backend_buffer_free(bufs[d]);
                ggml_free(ctx[d]);
            }

            const uint64_t sym_r = ok ? count_bitdiffs(out_r[0], out_r[1], "fn_sym_r", true) : 1;
            const uint64_t sym_m = ok ? count_bitdiffs(out_m[0], out_m[1], "fn_sym_m", true) : 1;
            const uint64_t ref_rd = ok ? count_bitdiffs(out_r[0], ref_r, "fn_ref_r", true) : 1;
            const uint64_t ref_md = ok ? count_bitdiffs(out_m[0], ref_m, "fn_ref_m", true) : 1;
            float max_abs = 0.0f;
            for (size_t k = 0; k < ne; ++k) {
                max_abs = std::max(max_abs, std::fabs(out_m[0][k] - ref_m[k]));
            }
            const uint64_t cdiff = (ok ? 0 : 1) + sym_r + sym_m + ref_rd + ref_md;
            arm_diffs += cdiff;
            std::printf("UNIT fuse_norm arm %s T %d H %d alias %s sym_r %llu sym_m %llu ref_r_diff %llu ref_m_bitdiff %llu max_abs %.3e %s\n",
                        arm.name, tc.T, tc.H, alias_name(tc.alias),
                        (unsigned long long) sym_r, (unsigned long long) sym_m,
                        (unsigned long long) ref_rd, (unsigned long long) ref_md,
                        max_abs, cdiff == 0 ? "PASS" : "FAIL");
            std::fflush(stdout);
        }

        // 2. Odd-length (n=11) CUDA graph capture + 104 replays + interleaved eager calls.
        {
            const int n_ops = 11;
            const int T = 6, H = 5120;
            const size_t ne = (size_t) T * (size_t) H;
            std::mt19937 rng(0x62620000u + (arm.expect_tag3 ? 1u : 0u) + (arm.want_p2p ? 2u : 0u));
            std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
            std::uniform_real_distribution<float> gdist(0.6f, 1.4f);
            std::vector<float> h_p[2] = { std::vector<float>(ne), std::vector<float>(ne) };
            std::vector<float> h_x(ne), h_g(H), ref_r, ref_m;
            for (size_t k = 0; k < ne; ++k) { h_p[0][k] = dist(rng); h_p[1][k] = dist(rng); h_x[k] = dist(rng); }
            for (int c = 0; c < H; ++c) { h_g[c] = gdist(rng); }
            run_unfused_ref(T, H, eps, h_p, h_x, h_g, ref_r, ref_m);

            ggml_init_params ip = { 64 * ggml_tensor_overhead(), nullptr, true };
            ggml_context * ctx[2] = { ggml_init(ip), ggml_init(ip) };
            ggml_tensor * tp[2], * tx[2], * tr[2], * tn[2], * tg[2], * tm[2];
            ggml_backend_buffer_t bufs[2];
            for (int d = 0; d < 2; ++d) {
                tp[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, T);
                tp[d]->flags |= GGML_TENSOR_FLAG_COMPUTE;
                tx[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, T);
                tg[d] = ggml_new_tensor_1d(ctx[d], GGML_TYPE_F32, H);
                tr[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, T);
                tn[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, T);
                memcpy(tn[d]->op_params, &eps, sizeof(float));
                tm[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, T);
                bufs[d] = ggml_backend_alloc_ctx_tensors(ctx[d], be[d]);
                ggml_backend_tensor_set(tp[d], h_p[d].data(), 0, ne * sizeof(float));
                ggml_backend_tensor_set(tx[d], h_x.data(),    0, ne * sizeof(float));
                ggml_backend_tensor_set(tg[d], h_g.data(),    0, (size_t) H * sizeof(float));
            }
            sync_both(streams);

            cudaGraph_t     graphs[2] = { nullptr, nullptr };
            cudaGraphExec_t execs[2]  = { nullptr, nullptr };
            watchdog.begin(arm.name, "fuse_norm_cap104", n_ops);
            ggml_cuda_ar_lockstep_capture_begin(p_fn, n_ops);
            for (int d = 0; d < 2; ++d) {
                CUDA_CK(cudaSetDevice(d));
                CUDA_CK(cudaStreamBeginCapture(streams[d], cudaStreamCaptureModeRelaxed));
            }
            bool cap_ok = true;
            for (int k = 0; k < n_ops; ++k) {
                cap_ok = cap_ok && ggml_cuda_ar_allreduce_add_rms_norm(p_fn, be, tp, tx, tr, tn, tg, tm);
            }
            for (int d = 0; d < 2; ++d) {
                CUDA_CK(cudaSetDevice(d));
                CUDA_CK(cudaStreamEndCapture(streams[d], &graphs[d]));
                CUDA_CK(cudaGraphInstantiate(&execs[d], graphs[d], nullptr, nullptr, 0));
            }
            ggml_cuda_ar_lockstep_capture_end(p_fn);

            uint64_t c104_diffs = cap_ok ? 0 : 1;
            std::vector<float> out_r[2], out_m[2];
            for (int r = 0; r < 104; ++r) {
                for (int d = 0; d < 2; ++d) {
                    CUDA_CK(cudaSetDevice(d));
                    CUDA_CK(cudaGraphLaunch(execs[d], streams[d]));
                }
                ggml_cuda_ar_lockstep_note_graph_replay(p_fn, n_ops);
                if (r == 0 || r == 51 || r == 103) {
                    sync_both(streams);
                    for (int d = 0; d < 2; ++d) {
                        out_r[d].resize(ne); out_m[d].resize(ne);
                        ggml_backend_tensor_get(tr[d], out_r[d].data(), 0, ne * sizeof(float));
                        ggml_backend_tensor_get(tm[d], out_m[d].data(), 0, ne * sizeof(float));
                    }
                    c104_diffs += count_bitdiffs(out_r[0], out_r[1], "fn_c104_sr", true);
                    c104_diffs += count_bitdiffs(out_m[0], out_m[1], "fn_c104_sm", true);
                    c104_diffs += count_bitdiffs(out_r[0], ref_r,    "fn_c104_rr", true);
                    c104_diffs += count_bitdiffs(out_m[0], ref_m,    "fn_c104_rm", true);
                }
                if (r == 30 || r == 70) {
                    if (!ggml_cuda_ar_allreduce_add_rms_norm(p_fn, be, tp, tx, tr, tn, tg, tm)) {
                        c104_diffs += 1;
                    }
                }
            }
            sync_both(streams);
            for (int d = 0; d < 2; ++d) {
                CUDA_CK(cudaSetDevice(d));
                CUDA_CK(cudaGraphExecDestroy(execs[d]));
                CUDA_CK(cudaGraphDestroy(graphs[d]));
                ggml_backend_buffer_free(bufs[d]);
                ggml_free(ctx[d]);
            }
            watchdog.end();
            arm_diffs += c104_diffs;
            std::printf("UNIT fuse_norm_cap104 arm %s n_ops %d replays 104 bitdiff %llu %s\n",
                        arm.name, n_ops, (unsigned long long) c104_diffs, c104_diffs == 0 ? "PASS" : "FAIL");
            std::fflush(stdout);
        }

        // 3. For tag3_fn arms: test 16-bit tag wrap (eager epoch reset with growing nrows/ncols
        //    AND in-kernel 65535 -> 1 wrap inside captured graph).
        if (arm.expect_tag3) {
            uint64_t fwrap_diffs = 0;
            const int T_big = 6, H_big = 5120;
            const int T_sml = 1, H_sml = 2048;
            const size_t ne_big = (size_t) T_big * H_big;
            const size_t ne_sml = (size_t) T_sml * H_sml;
            std::mt19937 rng(0x74740000u + (arm.want_p2p ? 1u : 0u));
            std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
            std::uniform_real_distribution<float> gdist(0.7f, 1.3f);
            std::vector<float> pb[2] = { std::vector<float>(ne_big), std::vector<float>(ne_big) };
            std::vector<float> pb_poison[2] = { std::vector<float>(ne_big), std::vector<float>(ne_big) };
            std::vector<float> ps[2] = { std::vector<float>(ne_sml), std::vector<float>(ne_sml) };
            std::vector<float> xb(ne_big), gb(H_big), xs(ne_sml), gs(H_sml);
            for (size_t k = 0; k < ne_big; ++k) { pb[0][k] = dist(rng); pb[1][k] = dist(rng); xb[k] = dist(rng); }
            for (size_t k = 0; k < ne_big; ++k) { pb_poison[0][k] = dist(rng) + 7.5f; pb_poison[1][k] = dist(rng) - 7.5f; }
            for (int c = 0; c < H_big; ++c) { gb[c] = gdist(rng); }
            for (size_t k = 0; k < ne_sml; ++k) { ps[0][k] = dist(rng); ps[1][k] = dist(rng); xs[k] = dist(rng); }
            for (int c = 0; c < H_sml; ++c) { gs[c] = gdist(rng); }
            std::vector<float> ref_rb, ref_mb, ref_rs, ref_ms;
            run_unfused_ref(T_big, H_big, eps, pb, xb, gb, ref_rb, ref_mb);
            run_unfused_ref(T_sml, H_sml, eps, ps, xs, gs, ref_rs, ref_ms);

            auto alloc_fn = [&](int T, int H, const std::vector<float> hp[2], const std::vector<float> & hx,
                                const std::vector<float> & hg, ggml_context * ctx[2], ggml_backend_buffer_t bufs[2],
                                ggml_tensor * tp[2], ggml_tensor * tx[2], ggml_tensor * tr[2],
                                ggml_tensor * tn[2], ggml_tensor * tg[2], ggml_tensor * tm[2]) {
                ggml_init_params ip = { 32 * ggml_tensor_overhead(), nullptr, true };
                const size_t ne = (size_t) T * (size_t) H;
                for (int d = 0; d < 2; ++d) {
                    ctx[d] = ggml_init(ip);
                    tp[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, T);
                    tp[d]->flags |= GGML_TENSOR_FLAG_COMPUTE;
                    tx[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, T);
                    tg[d] = ggml_new_tensor_1d(ctx[d], GGML_TYPE_F32, H);
                    tr[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, T);
                    tn[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, T);
                    memcpy(tn[d]->op_params, &eps, sizeof(float));
                    tm[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, T);
                    bufs[d] = ggml_backend_alloc_ctx_tensors(ctx[d], be[d]);
                    ggml_backend_tensor_set(tp[d], hp[d].data(), 0, ne * sizeof(float));
                    ggml_backend_tensor_set(tx[d], hx.data(),    0, ne * sizeof(float));
                    ggml_backend_tensor_set(tg[d], hg.data(),    0, (size_t) H * sizeof(float));
                }
            };

            ggml_context * ctx_b[2], * ctx_p[2], * ctx_s[2];
            ggml_backend_buffer_t buf_b[2], buf_p[2], buf_s[2];
            ggml_tensor * tpb[2], * txb[2], * trb[2], * tnb[2], * tgb[2], * tmb[2];
            ggml_tensor * tpp[2], * txp[2], * trp[2], * tnp[2], * tgp[2], * tmp[2];
            ggml_tensor * tps[2], * txs[2], * trs[2], * tns[2], * tgs[2], * tms[2];
            alloc_fn(T_big, H_big, pb,        xb, gb, ctx_b, buf_b, tpb, txb, trb, tnb, tgb, tmb);
            alloc_fn(T_big, H_big, pb_poison, xb, gb, ctx_p, buf_p, tpp, txp, trp, tnp, tgp, tmp);
            alloc_fn(T_sml, H_sml, ps,        xs, gs, ctx_s, buf_s, tps, txs, trs, tns, tgs, tms);
            sync_both(streams);

            auto seed_fn_poison_tag2 = [&]() {
                // counter=1 -> next call on each slot writes poison tag 2 across all 6x5120 rows!
                ggml_cuda_ar_tag3_set_wrap_test_state(p_fn, 1u, 0ull, /*clear_stage=*/ true);
                for (int k = 0; k < 2; ++k) {
                    GGML_ASSERT(ggml_cuda_ar_allreduce_add_rms_norm(p_fn, be, tpp, txp, trp, tnp, tgp, tmp));
                }
                sync_both(streams);
            };

            watchdog.begin(arm.name, "fuse_norm_tag3_wrap", 4);
            // Negative control: no reset -> 2 small calls (1x2048) write tag 1 into row 0 low cols
            // only, leaving poison tag 2 in rows 1..5 & row 0 high cols -> skewed big calls at tag 2
            // MUST observe stale poison!
            seed_fn_poison_tag2();
            ggml_cuda_ar_tag3_set_wrap_test_state(p_fn, 0u, 0ull, /*clear_stage=*/ false);
            for (int k = 0; k < 2; ++k) {
                GGML_ASSERT(ggml_cuda_ar_allreduce_add_rms_norm(p_fn, be, tps, txs, trs, tns, tgs, tms));
            }
            sync_both(streams);
            // Both slots now have row0 counter=1 (next tag=2) and rows 1..5 counter=0; set counter=1
            // uniformly so ALL 6 rows poll tag 2 without triggering reset (epoch_uses=1 < EPOCH_LIMIT).
            ggml_cuda_ar_tag3_set_wrap_test_state(p_fn, 1u, 1ull, /*clear_stage=*/ false);
            CUDA_CK(cudaSetDevice(1));
            launch_skew(streams[1], 1500ull * cycles_per_us[1], d_skew_sink[1]);
            GGML_ASSERT(ggml_cuda_ar_allreduce_add_rms_norm(p_fn, be, tpb, txb, trb, tnb, tgb, tmb));
            sync_both(streams);
            std::vector<float> neg_ob0(ne_big);
            ggml_backend_tensor_get(tmb[0], neg_ob0.data(), 0, ne_big * sizeof(float));
            const uint64_t fn_neg_diffs = count_bitdiffs(neg_ob0, ref_mb, "fn_wrap_neg", false);
            if (fn_neg_diffs == 0) {
                std::fprintf(stderr, "FAIL: fuse_norm_tag3_wrap (%s) negative control did not detect stale tag 2\n", arm.name);
                fwrap_diffs += 1;
            }

            // Positive control: identical sequence except small calls start at EPOCH_LIMIT ->
            // reset_slot clears ALL 8 rows + counters in both slots before small calls write tag 1;
            // then big calls run at counter=1, epoch_uses=1 (NO reset -> 1500 us GPU1 skew takes
            // full effect!) on BOTH slots and MUST achieve 0 bitdiff!
            seed_fn_poison_tag2();
            ggml_cuda_ar_tag3_epoch_reset_reset_count();
            ggml_cuda_ar_tag3_set_wrap_test_state(p_fn, 65535u, GGML_CUDA_AR_TAG3_EPOCH_LIMIT, /*clear_stage=*/ false);
            for (int k = 0; k < 2; ++k) {
                GGML_ASSERT(ggml_cuda_ar_allreduce_add_rms_norm(p_fn, be, tps, txs, trs, tns, tgs, tms));
            }
            sync_both(streams);
            {
                std::vector<float> os0(ne_sml);
                ggml_backend_tensor_get(tms[0], os0.data(), 0, ne_sml * sizeof(float));
                fwrap_diffs += count_bitdiffs(os0, ref_ms, "fn_wrap_pos_sml", true);
            }
            const uint64_t resets = ggml_cuda_ar_tag3_epoch_reset_count();
            if (resets < 2) {
                fwrap_diffs += 1;
            }
            // Set counter=1 across all 6 rows (next tag=2, matching the cleared poison tag) with
            // epoch_uses=1 (no reset -> 1500 us GPU1 skew is 100% preserved on both slots!).
            ggml_cuda_ar_tag3_set_wrap_test_state(p_fn, 1u, 1ull, /*clear_stage=*/ false);
            for (int k = 0; k < 2; ++k) {
                CUDA_CK(cudaSetDevice(1));
                launch_skew(streams[1], 1500ull * cycles_per_us[1], d_skew_sink[1]);
                GGML_ASSERT(ggml_cuda_ar_allreduce_add_rms_norm(p_fn, be, tpb, txb, trb, tnb, tgb, tmb));
                sync_both(streams);
                std::vector<float> ob0(ne_big), ob1(ne_big);
                ggml_backend_tensor_get(tmb[0], ob0.data(), 0, ne_big * sizeof(float));
                ggml_backend_tensor_get(tmb[1], ob1.data(), 0, ne_big * sizeof(float));
                fwrap_diffs += count_bitdiffs(ob0, ref_mb, "fn_wrap_pos_big", true);
                fwrap_diffs += count_bitdiffs(ob0, ob1,    "fn_wrap_pos_sym", true);
            }

            // In-kernel 65535 -> 1 wrap inside captured graph.
            ggml_cuda_ar_tag3_set_wrap_test_state(p_fn, 65533u, 0ull, /*clear_stage=*/ true);
            cudaGraph_t     graphs[2] = { nullptr, nullptr };
            cudaGraphExec_t execs[2]  = { nullptr, nullptr };
            ggml_cuda_ar_lockstep_capture_begin(p_fn, 4);
            for (int d = 0; d < 2; ++d) {
                CUDA_CK(cudaSetDevice(d));
                CUDA_CK(cudaStreamBeginCapture(streams[d], cudaStreamCaptureModeRelaxed));
            }
            for (int k = 0; k < 4; ++k) {
                GGML_ASSERT(ggml_cuda_ar_allreduce_add_rms_norm(p_fn, be, tpb, txb, trb, tnb, tgb, tmb));
            }
            for (int d = 0; d < 2; ++d) {
                CUDA_CK(cudaSetDevice(d));
                CUDA_CK(cudaStreamEndCapture(streams[d], &graphs[d]));
                CUDA_CK(cudaGraphInstantiate(&execs[d], graphs[d], nullptr, nullptr, 0));
            }
            ggml_cuda_ar_lockstep_capture_end(p_fn);
            for (int r = 0; r < 10; ++r) {
                for (int d = 0; d < 2; ++d) {
                    CUDA_CK(cudaSetDevice(d));
                    CUDA_CK(cudaGraphLaunch(execs[d], streams[d]));
                }
                ggml_cuda_ar_lockstep_note_graph_replay(p_fn, 4);
                sync_both(streams);
                std::vector<float> ob0(ne_big), ob1(ne_big);
                ggml_backend_tensor_get(tmb[0], ob0.data(), 0, ne_big * sizeof(float));
                ggml_backend_tensor_get(tmb[1], ob1.data(), 0, ne_big * sizeof(float));
                fwrap_diffs += count_bitdiffs(ob0, ref_mb, "fn_gwrap_big", true);
                fwrap_diffs += count_bitdiffs(ob0, ob1,    "fn_gwrap_sym", true);
            }
            for (int d = 0; d < 2; ++d) {
                CUDA_CK(cudaSetDevice(d));
                CUDA_CK(cudaGraphExecDestroy(execs[d]));
                CUDA_CK(cudaGraphDestroy(graphs[d]));
                ggml_backend_buffer_free(buf_b[d]); ggml_free(ctx_b[d]);
                ggml_backend_buffer_free(buf_p[d]); ggml_free(ctx_p[d]);
                ggml_backend_buffer_free(buf_s[d]); ggml_free(ctx_s[d]);
            }
            watchdog.end();
            arm_diffs += fwrap_diffs;
            std::printf("UNIT fuse_norm_tag3_wrap arm %s neg_diffs=%llu epoch_resets=%llu bitdiff %llu %s\n",
                        arm.name, (unsigned long long) fn_neg_diffs, (unsigned long long) resets,
                        (unsigned long long) fwrap_diffs, fwrap_diffs == 0 ? "PASS" : "FAIL");
            std::fflush(stdout);
        }

        const uint64_t fn_cnt = ggml_cuda_ar_fuse_norm_launch_count();
        const uint64_t t3_cnt = ggml_cuda_ar_tag3_fn_launch_count();
        if (fn_cnt == 0 || (arm.expect_tag3 && t3_cnt == 0) || (!arm.expect_tag3 && t3_cnt != 0) ||
                ggml_cuda_ar_pipeline_error(p_fn) != 0) {
            std::fprintf(stderr, "FAIL: fuse_norm (%s) engagement/err check fn=%llu tag3=%llu err=0x%x\n",
                         arm.name, (unsigned long long) fn_cnt, (unsigned long long) t3_cnt,
                         ggml_cuda_ar_pipeline_error(p_fn));
            arm_diffs += 1;
        }
        total_diffs += arm_diffs;
        ggml_cuda_ar_pipeline_free(p_fn);
    }

    // 4. Decline guards (T=9, flag off, bad alias, wrong device, eps<0, bf16_threshold=0, RMS_NORM_VEC=1).
    {
        set_env_var("GGML_CUDA_AR_P2P", "0");
        set_env_var("GGML_CUDA_AR_TAG3", "1");
        set_env_var("GGML_CUDA_AR_FUSE_NORM", "1");
        set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "1");
        ggml_cuda_ar_pipeline * p_fn = ggml_cuda_ar_pipeline_init(devs, 2);

        set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "0");
        ggml_cuda_ar_pipeline * p_fp32 = ggml_cuda_ar_pipeline_init(devs, 2);
        set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "1");

        const int H = 2048;
        const float eps = 1e-6f, neg_eps = -1e-6f;
        ggml_init_params ip = { 64 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx[2] = { ggml_init(ip), ggml_init(ip) };
        ggml_tensor * tp[2], * tx[2], * tr[2], * tn[2], * tg[2], * tm[2];
        ggml_tensor * tp9[2], * tx9[2], * tr9[2], * tn9[2], * tm9[2], * tn_neg[2];
        ggml_backend_buffer_t bufs[2];
        for (int d = 0; d < 2; ++d) {
            tp[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, 4); tp[d]->flags |= GGML_TENSOR_FLAG_COMPUTE;
            tx[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, 4);
            tr[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, 4);
            tn[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, 4); memcpy(tn[d]->op_params, &eps, sizeof(float));
            tg[d] = ggml_new_tensor_1d(ctx[d], GGML_TYPE_F32, H);
            tm[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, 4);
            tp9[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, 9); tp9[d]->flags |= GGML_TENSOR_FLAG_COMPUTE;
            tx9[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, 9);
            tr9[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, 9);
            tn9[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, 9); memcpy(tn9[d]->op_params, &eps, sizeof(float));
            tm9[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, 9);
            tn_neg[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, H, 4); memcpy(tn_neg[d]->op_params, &neg_eps, sizeof(float));
            bufs[d] = ggml_backend_alloc_ctx_tensors(ctx[d], be[d]);
        }
        ggml_tensor * wrong_dev[2] = { tp[1], tp[0] };
        const bool d_t9    = !ggml_cuda_ar_fuse_norm_fits(p_fn,   tp9, tx9, tr9, tn9, tg, tm9);
        const bool d_off   = !ggml_cuda_ar_fuse_norm_fits(p_ref,  tp,  tx,  tr,  tn,  tg, tm);
        const bool d_alias = !ggml_cuda_ar_fuse_norm_fits(p_fn,   tp,  tx,  tr,  tn,  tg, tr); // res_dst == norm_dst
        const bool d_dev   = !ggml_cuda_ar_fuse_norm_fits(p_fn,   wrong_dev, tx, tr, tn, tg, tm);
        const bool d_eps   = !ggml_cuda_ar_fuse_norm_fits(p_fn,   tp,  tx,  tr,  tn_neg, tg, tm);
        const bool d_fp32  = !ggml_cuda_ar_fuse_norm_fits(p_fp32, tp,  tx,  tr,  tn,  tg, tm);
        set_env_var("GGML_CUDA_RMS_NORM_VEC", "1");
        const bool d_vec   = !ggml_cuda_ar_fuse_norm_fits(p_fn,   tp,  tx,  tr,  tn,  tg, tm);
        set_env_var("GGML_CUDA_RMS_NORM_VEC", "0");

        const bool all_ok = d_t9 && d_off && d_alias && d_dev && d_eps && d_fp32 && d_vec;
        std::printf("UNIT fuse_norm_declines t9=%d off=%d alias=%d dev=%d eps=%d fp32=%d vec=%d %s\n",
                    (int) d_t9, (int) d_off, (int) d_alias, (int) d_dev, (int) d_eps, (int) d_fp32, (int) d_vec,
                    all_ok ? "PASS" : "FAIL");
        if (!all_ok) { total_diffs += 1; }

        // The 8-bit wire is per tensor. With GGML_CUDA_AR_Q8=1 the fused BF16 path must still take a tensor under the Q8
        // threshold (small decode tensor, 4 x 2048 F32 = 32,768 B) and decline one at or over it.
        {
            ggml_cuda_ar_pipeline * p_q8_small = nullptr, * p_q8_big = nullptr;
            set_env_var("GGML_CUDA_AR_Q8", "1");
            set_env_var("GGML_CUDA_AR_Q8_THRESHOLD", "65536");
            p_q8_small = ggml_cuda_ar_pipeline_init(devs, 2);
            set_env_var("GGML_CUDA_AR_Q8_THRESHOLD", "16384");
            p_q8_big = ggml_cuda_ar_pipeline_init(devs, 2);
            set_env_var("GGML_CUDA_AR_Q8", "0");
            set_env_var("GGML_CUDA_AR_Q8_THRESHOLD", nullptr);
            const bool q8_on     = p_q8_small && p_q8_big && ggml_cuda_ar_pipeline_is_q8(p_q8_small) && ggml_cuda_ar_pipeline_is_q8(p_q8_big);
            const bool fits_fn   = ggml_cuda_ar_fuse_norm_fits(p_fn, tp, tx, tr, tn, tg, tm); // control: same tensors, Q8 off
            const bool q8_small  = q8_on && ggml_cuda_ar_fuse_norm_fits(p_q8_small, tp, tx, tr, tn, tg, tm);  // below threshold: fused
            const bool q8_big    = q8_on && !ggml_cuda_ar_fuse_norm_fits(p_q8_big, tp, tx, tr, tn, tg, tm);   // over threshold: declines
            const bool q8_ok     = q8_on && fits_fn && q8_small && q8_big;
            std::printf("UNIT fuse_norm_q8_per_tensor q8_on=%d control_fits=%d below_thr_fits=%d over_thr_declines=%d %s\n",
                        (int) q8_on, (int) fits_fn, (int) q8_small, (int) q8_big, q8_ok ? "PASS" : "FAIL");
            if (!q8_ok) { total_diffs += 1; }
            if (p_q8_small) { ggml_cuda_ar_pipeline_free(p_q8_small); }
            if (p_q8_big)   { ggml_cuda_ar_pipeline_free(p_q8_big); }
        }
        for (int d = 0; d < 2; ++d) { ggml_backend_buffer_free(bufs[d]); ggml_free(ctx[d]); }
        ggml_cuda_ar_pipeline_free(p_fp32);
        ggml_cuda_ar_pipeline_free(p_fn);
    }

    ggml_cuda_ar_pipeline_free(p_ref);
    set_env_var("GGML_CUDA_AR_P2P", nullptr);
    set_env_var("GGML_CUDA_AR_Q8", nullptr);
    set_env_var("GGML_CUDA_AR_TAGGED", nullptr);
    set_env_var("GGML_CUDA_AR_TAG3", nullptr);
    set_env_var("GGML_CUDA_AR_FUSE_NORM", nullptr);
    set_env_var("GGML_CUDA_AR_LOCKSTEP", nullptr);
    set_env_var("GGML_CUDA_TS_AR_POOL", nullptr);
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_TIMEOUT_MS", nullptr);
    set_env_var("GGML_CUDA_RMS_NORM_VEC", nullptr);
    return total_diffs;
}

struct MetaSplitMap {
    std::map<std::string, ggml_backend_meta_split_state> entries;
};

// GGML_CUDA_AR_FUSE_SANDWICH: fused AR + sandwich norms (Gemma) vs the real ggml-cuda unfused chain
//   AR(P) -> RMS_NORM(eps_post) -> MUL(gamma_post) -> ADD(X) [-> MUL(out_scale)] -> RMS_NORM(eps) -> MUL(gamma_pre)
// Bit-identity of R and M on both GPUs and vs the reference, 256- and 1024-thread kernels, ring + tag3, aliasing, declines.
static uint64_t test_fuse_sandwich(ggml_backend_t be[2], cudaStream_t streams[2], HangWatchdog & watchdog, bool hw_p2p_capable) {
    const int devs[2] = { 0, 1 };
    uint64_t total = 0;
    const float eps_post = 1e-6f, eps_pre = 1e-5f; // different, so a swap shows

    set_env_var("GGML_CUDA_AR_P2P", "0");
    set_env_var("GGML_CUDA_AR_Q8", "0");
    set_env_var("GGML_CUDA_AR_TAGGED", "0");
    set_env_var("GGML_CUDA_AR_TAG3", "0");
    set_env_var("GGML_CUDA_AR_FUSE_NORM", "0");
    set_env_var("GGML_CUDA_AR_FUSE_SANDWICH", "0");
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
    set_env_var("GGML_CUDA_TS_AR_POOL", "0");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "1");
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
    set_env_var("GGML_CUDA_RMS_NORM_VEC", "0");
    ggml_cuda_ar_pipeline * p_ref = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_ref) {
        std::fprintf(stderr, "FAIL: fuse_sandwich ref pipeline init\n");
        return 1;
    }

    struct Bufs {
        ggml_context * ctx[2];
        ggml_backend_buffer_t buf[2];
        ggml_tensor * p[2], * x[2], * g1[2], * g2[2], * s[2], * n1[2], * n2[2], * r[2], * m[2];
    };
    enum Alias { A_NONE = 0, A_R_EQ_P, A_R_EQ_X, A_M_EQ_P, A_M_EQ_X };
    static const char * alias_names[] = { "disjoint", "res_eq_partial", "res_eq_resid", "norm_eq_partial", "norm_eq_resid" };

    auto fill = [&](Bufs & b, int T, int H, const std::vector<float> h_p[2], const std::vector<float> & h_x,
                    const std::vector<float> & h_g1, const std::vector<float> & h_g2, float h_s) {
        const size_t ne = (size_t) T * (size_t) H;
        for (int d = 0; d < 2; ++d) {
            ggml_backend_tensor_set(b.p[d], h_p[d].data(), 0, ne * sizeof(float));
            ggml_backend_tensor_set(b.x[d], h_x.data(), 0, ne * sizeof(float));
            ggml_backend_tensor_set(b.g1[d], h_g1.data(), 0, (size_t) H * sizeof(float));
            ggml_backend_tensor_set(b.g2[d], h_g2.data(), 0, (size_t) H * sizeof(float));
            if (b.s[d]) {
                ggml_backend_tensor_set(b.s[d], &h_s, 0, sizeof(float));
            }
        }
        sync_both(streams);
    };
    auto free_bufs = [](Bufs & b) {
        for (int d = 0; d < 2; ++d) {
            ggml_backend_buffer_free(b.buf[d]);
            ggml_free(b.ctx[d]);
        }
    };

    // reference: stock BF16-wire AR in place on P, then the unfused graph on each GPU (the CUDA backend applies its
    // own RMS_NORM+MUL+ADD and RMS_NORM+MUL fusions exactly as in a model graph)
    auto run_ref = [&](int T, int H, bool scale, const std::vector<float> h_p[2], const std::vector<float> & h_x,
                       const std::vector<float> & h_g1, const std::vector<float> & h_g2, float h_s,
                       std::vector<float> & ref_r, std::vector<float> & ref_m) {
        const size_t ne = (size_t) T * (size_t) H;
        Bufs b = {};
        ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        for (int d = 0; d < 2; ++d) {
            b.ctx[d] = ggml_init(ip);
            b.p[d]  = ggml_new_tensor_2d(b.ctx[d], GGML_TYPE_F32, H, T);
            b.p[d]->flags |= GGML_TENSOR_FLAG_COMPUTE;
            b.x[d]  = ggml_new_tensor_2d(b.ctx[d], GGML_TYPE_F32, H, T);
            b.g1[d] = ggml_new_tensor_1d(b.ctx[d], GGML_TYPE_F32, H);
            b.g2[d] = ggml_new_tensor_1d(b.ctx[d], GGML_TYPE_F32, H);
            b.s[d]  = scale ? ggml_new_tensor_1d(b.ctx[d], GGML_TYPE_F32, 1) : nullptr;
            ggml_tensor * add = ggml_add(b.ctx[d], ggml_mul(b.ctx[d], ggml_rms_norm(b.ctx[d], b.p[d], eps_post), b.g1[d]), b.x[d]);
            b.r[d] = scale ? ggml_mul(b.ctx[d], add, b.s[d]) : add;
            b.m[d] = ggml_mul(b.ctx[d], ggml_rms_norm(b.ctx[d], b.r[d], eps_pre), b.g2[d]);
            b.buf[d] = ggml_backend_alloc_ctx_tensors(b.ctx[d], be[d]);
        }
        fill(b, T, H, h_p, h_x, h_g1, h_g2, h_s);
        GGML_ASSERT(ggml_cuda_ar_allreduce(p_ref, be, b.p));
        for (int d = 0; d < 2; ++d) {
            ggml_cgraph * gf = ggml_new_graph(b.ctx[d]);
            ggml_build_forward_expand(gf, b.m[d]);
            GGML_ASSERT(ggml_backend_graph_compute(be[d], gf) == GGML_STATUS_SUCCESS);
        }
        sync_both(streams);
        ref_r.resize(ne);
        ref_m.resize(ne);
        ggml_backend_tensor_get(b.r[0], ref_r.data(), 0, ne * sizeof(float));
        ggml_backend_tensor_get(b.m[0], ref_m.data(), 0, ne * sizeof(float));
        free_bufs(b);
    };

    // fused-call tensors (rms nodes only carry eps); s_ne != 1 / gamma_post length != H build decline cases
    auto make_fused = [&](Bufs & b, int T, int H, bool scale, Alias alias, int s_ne, int g1_ne, float eps_post_v) {
        ggml_init_params ip = { 32 * ggml_tensor_overhead(), nullptr, true };
        for (int d = 0; d < 2; ++d) {
            b.ctx[d] = ggml_init(ip);
            b.p[d]  = ggml_new_tensor_2d(b.ctx[d], GGML_TYPE_F32, H, T);
            b.p[d]->flags |= GGML_TENSOR_FLAG_COMPUTE;
            b.x[d]  = ggml_new_tensor_2d(b.ctx[d], GGML_TYPE_F32, H, T);
            b.g1[d] = ggml_new_tensor_1d(b.ctx[d], GGML_TYPE_F32, g1_ne);
            b.g2[d] = ggml_new_tensor_1d(b.ctx[d], GGML_TYPE_F32, H);
            b.s[d]  = scale ? ggml_new_tensor_1d(b.ctx[d], GGML_TYPE_F32, s_ne) : nullptr;
            b.n1[d] = ggml_new_tensor_2d(b.ctx[d], GGML_TYPE_F32, H, T);
            memcpy(b.n1[d]->op_params, &eps_post_v, sizeof(float));
            b.n2[d] = ggml_new_tensor_2d(b.ctx[d], GGML_TYPE_F32, H, T);
            memcpy(b.n2[d]->op_params, &eps_pre, sizeof(float));
            b.r[d] = alias == A_R_EQ_P ? b.p[d] : alias == A_R_EQ_X ? b.x[d] : ggml_new_tensor_2d(b.ctx[d], GGML_TYPE_F32, H, T);
            b.m[d] = alias == A_M_EQ_P ? b.p[d] : alias == A_M_EQ_X ? b.x[d] : ggml_new_tensor_2d(b.ctx[d], GGML_TYPE_F32, H, T);
            b.buf[d] = ggml_backend_alloc_ctx_tensors(b.ctx[d], be[d]);
        }
    };
    auto call = [&](ggml_cuda_ar_pipeline * p, Bufs & b) {
        return ggml_cuda_ar_allreduce_sandwich_norm(p, be, b.p, b.g1, b.x, b.s, b.r, b.n1, b.n2, b.g2, b.m);
    };

    struct Arm { const char * name; const char * tag3; const char * p2p; bool want_p2p; };
    std::vector<Arm> arms = { { "untagged_host", "0", "0", false }, { "tag3_host", "1", "0", false } };
    const char * p2p_ok = getenv("GGML_CUDA_P2P_CONFIRMED"); // P2P arms are opt-in
    if (hw_p2p_capable && p2p_ok != nullptr && atoi(p2p_ok) == 1) {
        arms.push_back({ "tag3_p2p", "1", "1", true });
    }
    for (const auto & arm : arms) {
        set_env_var("GGML_CUDA_AR_P2P", arm.p2p);
        set_env_var("GGML_CUDA_AR_TAG3", arm.tag3);
        set_env_var("GGML_CUDA_AR_FUSE_NORM", "0");      // the sandwich knob alone must allocate the fused-norm ring
        set_env_var("GGML_CUDA_AR_FUSE_SANDWICH", "1");
        set_env_var("GGML_CUDA_AR_TIMEOUT_MS", "30000");
        ggml_cuda_ar_pipeline * p_fn = ggml_cuda_ar_pipeline_init(devs, 2);
        if (!p_fn || !ggml_cuda_ar_pipeline_is_fuse_norm(p_fn)) {
            std::fprintf(stderr, "FAIL: fuse_sandwich (%s) pipeline init / ring not armed by GGML_CUDA_AR_FUSE_SANDWICH\n", arm.name);
            if (p_fn) { ggml_cuda_ar_pipeline_free(p_fn); }
            total += 1;
            continue;
        }
        if (arm.want_p2p && !ggml_cuda_ar_pipeline_is_p2p(p_fn)) {
            std::printf("SKIP fuse_sandwich_%s (P2P not enabled)\n", arm.name);
            ggml_cuda_ar_pipeline_free(p_fn);
            continue;
        }
        if (std::strcmp(arm.tag3, "1") == 0 && !ggml_cuda_ar_pipeline_is_tag3(p_fn)) {
            std::fprintf(stderr, "FAIL: fuse_sandwich (%s) tag3 not active\n", arm.name);
            ggml_cuda_ar_pipeline_free(p_fn);
            total += 1;
            continue;
        }
        ggml_cuda_ar_fuse_norm_reset_launch_count();

        struct Case { int T; int H; bool scale; Alias alias; };
        std::vector<Case> cases;
        for (int T : { 1, 4, 8 }) {
            for (int H : { 512, 5376 }) {
                for (bool sc : { false, true }) {
                    cases.push_back({ T, H, sc, A_NONE });
                }
            }
        }
        for (Alias a : { A_R_EQ_P, A_R_EQ_X, A_M_EQ_P, A_M_EQ_X }) {
            cases.push_back({ 4, 5376, true, a });
            cases.push_back({ 2, 512, false, a });
        }
        uint64_t n_launch = 0;
        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const Case & tc = cases[ci];
            const size_t ne = (size_t) tc.T * (size_t) tc.H;
            std::mt19937 rng(0x5a4d0000u + (uint32_t) (ci * 131 + tc.T * 17 + tc.H));
            std::uniform_real_distribution<float> dist(-3.0f, 3.0f), gdist(0.5f, 1.5f);
            std::vector<float> h_p[2] = { std::vector<float>(ne), std::vector<float>(ne) };
            std::vector<float> h_x(ne), h_g1(tc.H), h_g2(tc.H);
            for (size_t k = 0; k < ne; ++k) { h_p[0][k] = dist(rng); h_p[1][k] = dist(rng); h_x[k] = dist(rng); }
            for (int c = 0; c < tc.H; ++c) { h_g1[c] = gdist(rng); h_g2[c] = gdist(rng); }
            const float h_s = gdist(rng);

            std::vector<float> ref_r, ref_m;
            run_ref(tc.T, tc.H, tc.scale, h_p, h_x, h_g1, h_g2, h_s, ref_r, ref_m);

            Bufs b = {};
            make_fused(b, tc.T, tc.H, tc.scale, tc.alias, 1, tc.H, eps_post);
            fill(b, tc.T, tc.H, h_p, h_x, h_g1, h_g2, h_s);
            watchdog.begin(arm.name, "fuse_sandwich", tc.T);
            const bool ok = call(p_fn, b);
            sync_both(streams);
            watchdog.end();
            n_launch += ok;
            std::vector<float> out_r[2], out_m[2];
            for (int d = 0; d < 2; ++d) {
                out_r[d].resize(ne);
                out_m[d].resize(ne);
                ggml_backend_tensor_get(b.r[d], out_r[d].data(), 0, ne * sizeof(float));
                ggml_backend_tensor_get(b.m[d], out_m[d].data(), 0, ne * sizeof(float));
            }
            free_bufs(b);
            const uint64_t sym_r = ok ? count_bitdiffs(out_r[0], out_r[1], "sw_sym_r", true) : 1;
            const uint64_t sym_m = ok ? count_bitdiffs(out_m[0], out_m[1], "sw_sym_m", true) : 1;
            const uint64_t ref_rd = ok ? count_bitdiffs(out_r[0], ref_r, "sw_ref_r", true) : 1;
            const uint64_t ref_md = ok ? count_bitdiffs(out_m[0], ref_m, "sw_ref_m", true) : 1;
            const uint64_t cd = (ok ? 0 : 1) + sym_r + sym_m + ref_rd + ref_md;
            total += cd;
            std::printf("UNIT fuse_sandwich arm %s T %d H %d scale %d alias %s sym_r %llu sym_m %llu ref_r %llu ref_m %llu %s\n",
                        arm.name, tc.T, tc.H, tc.scale ? 1 : 0, alias_names[tc.alias], (unsigned long long) sym_r,
                        (unsigned long long) sym_m, (unsigned long long) ref_rd, (unsigned long long) ref_md, cd == 0 ? "PASS" : "FAIL");
            std::fflush(stdout);
        }
        if (ggml_cuda_ar_fuse_norm_launch_count() != n_launch || n_launch != cases.size()) {
            std::fprintf(stderr, "FAIL: fuse_sandwich (%s) launch count %llu vs %llu calls\n", arm.name,
                         (unsigned long long) ggml_cuda_ar_fuse_norm_launch_count(), (unsigned long long) n_launch);
            total += 1;
        }

        // declines: nothing enqueued, false returned
        {
            const float neg = -1.0f;
            struct Dec { const char * name; int s_ne; int g1_ne; float eps; ggml_cuda_ar_pipeline * p; };
            const Dec decs[] = {
                { "scale_2elem", 2, 5376, eps_post, p_fn },
                { "gamma_post_len", 1, 5375, eps_post, p_fn },
                { "eps_post_neg", 1, 5376, neg, p_fn },
                { "knob_off_pipeline", 1, 5376, eps_post, p_ref },
            };
            int bad = 0;
            for (const auto & dc : decs) {
                Bufs b = {};
                make_fused(b, 4, 5376, true, A_NONE, dc.s_ne, dc.g1_ne, dc.eps);
                const bool took = call(dc.p, b);
                sync_both(streams);
                free_bufs(b);
                if (took) {
                    std::fprintf(stderr, "FAIL: fuse_sandwich (%s) decline %s was accepted\n", arm.name, dc.name);
                    bad++;
                }
            }
            total += bad;
            std::printf("UNIT fuse_sandwich_declines arm %s %s\n", arm.name, bad == 0 ? "PASS" : "FAIL");
        }
        ggml_cuda_ar_pipeline_free(p_fn);
    }
    set_env_var("GGML_CUDA_AR_FUSE_SANDWICH", "0");
    ggml_cuda_ar_pipeline_free(p_ref);
    return total;
}

static ggml_backend_meta_split_state test_meta_split_cb(const ggml_tensor * t, void * ud) {
    const auto * sm = static_cast<const MetaSplitMap *>(ud);
    if (t != nullptr && t->name[0] != '\0') {
        auto it = sm->entries.find(t->name);
        if (it != sm->entries.end()) {
            return it->second;
        }
    }
    ggml_backend_meta_split_state ss{};
    ss.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    ss.n_segments = 1;
    ss.nr[0] = 1;
    return ss;
}

// End-to-end Meta backend test: 4-layer tensor-split graph allocated via ggml_gallocr
// (USAGE_COMPUTE -> 5 subgraphs, 3 fusable AR+ADD+RMS_NORM+MUL boundaries + 1 unfused AR+ADD)
// verifying stock vs FUSE vs TAG3_HOST vs FUSE+TAG3_HOST vs FUSE+TAG3_P2P across T=1,4,6,8.
static uint64_t test_meta_fuse_tag3(
        ggml_backend_t be[2], HangWatchdog & watchdog, bool hw_p2p_capable) {
    uint64_t total_diffs = 0;
    ggml_backend_dev_t gpus[2] = { ggml_backend_get_device(be[0]), ggml_backend_get_device(be[1]) };
    const int H = 2048;
    const int F = 2048;
    const float eps = 1e-6f;

    static MetaSplitMap sm;
    sm.entries.clear();
    {
        ggml_backend_meta_split_state ss_row = {};
        ss_row.axis = GGML_BACKEND_SPLIT_AXIS_1; ss_row.n_segments = 1; ss_row.nr[0] = 1; ss_row.ne[0] = F / 2; ss_row.ne[1] = F / 2;
        ggml_backend_meta_split_state ss_col = {};
        ss_col.axis = GGML_BACKEND_SPLIT_AXIS_0; ss_col.n_segments = 1; ss_col.nr[0] = 1; ss_col.ne[0] = F / 2; ss_col.ne[1] = F / 2;
        for (int l = 0; l < 4; ++l) {
            sm.entries["w_up_" + std::to_string(l)] = ss_row;
            sm.entries["w_dn_" + std::to_string(l)] = ss_col;
        }
    }

    uint64_t next_uid = 0x550000u;

    struct MetaRunRes {
        bool ok = false;
        uint64_t fn_launches      = 0;
        uint64_t tag3_ar_launches = 0;
        uint64_t tag3_fn_launches = 0;
        std::vector<std::vector<float>> y_by_t;
    };

    const int test_ts[] = { 1, 4, 6, 8 };

    auto run_arm = [&](const char * fn_env, const char * tag3_env, const char * p2p_env) -> MetaRunRes {
        MetaRunRes res;
        ggml_cuda_ar_fuse_norm_reset_launch_count();
        ggml_cuda_ar_tag3_ar_reset_launch_count();
        ggml_cuda_ar_tag3_fn_reset_launch_count();

        set_env_var("GGML_CUDA_AR_P2P", p2p_env);
        set_env_var("GGML_CUDA_AR_Q8", "0");
        set_env_var("GGML_CUDA_AR_TAGGED", "0");
        set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
        set_env_var("GGML_CUDA_TS_AR_POOL", "0");
        set_env_var("GGML_CUDA_AR_FUSE_NORM", fn_env);
        set_env_var("GGML_CUDA_AR_TAG3", tag3_env);
        set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "1");
        set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
        set_env_var("GGML_CUDA_RMS_NORM_VEC", "0");

        ggml_backend_dev_t mdev = ggml_backend_meta_device(gpus, 2, test_meta_split_cb, &sm);
        ggml_backend_t mbe = ggml_backend_dev_init(mdev, nullptr);
        if (!mbe) {
            return res;
        }

        ggml_init_params wip = { 64 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * wctx = ggml_init(wip);
        ggml_tensor * w_up[4], * w_dn[4], * gamma[3];
        for (int l = 0; l < 4; ++l) {
            w_up[l] = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, H, F);
            ggml_set_name(w_up[l], ("w_up_" + std::to_string(l)).c_str());
            w_dn[l] = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, F, H);
            ggml_set_name(w_dn[l], ("w_dn_" + std::to_string(l)).c_str());
            if (l < 3) {
                gamma[l] = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
                ggml_set_name(gamma[l], ("gamma_" + std::to_string(l)).c_str());
            }
        }
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, mbe);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::mt19937 rng(0x99331100u);
        std::uniform_real_distribution<float> dw(-0.04f, 0.04f);
        std::uniform_real_distribution<float> dg(0.8f, 1.2f);
        std::vector<float> hw((size_t) H * F), hg(H);
        for (int l = 0; l < 4; ++l) {
            for (auto & v : hw) { v = dw(rng); }
            ggml_backend_tensor_set(w_up[l], hw.data(), 0, hw.size() * sizeof(float));
            for (auto & v : hw) { v = dw(rng); }
            ggml_backend_tensor_set(w_dn[l], hw.data(), 0, hw.size() * sizeof(float));
            if (l < 3) {
                for (auto & v : hg) { v = dg(rng); }
                ggml_backend_tensor_set(gamma[l], hg.data(), 0, hg.size() * sizeof(float));
            }
        }

        res.ok = true;
        for (int cur_T : test_ts) {
            ggml_init_params xip = { 8 * ggml_tensor_overhead(), nullptr, true };
            ggml_context * xctx = ggml_init(xip);
            ggml_tensor * x_in = ggml_new_tensor_2d(xctx, GGML_TYPE_F32, H, cur_T);
            ggml_backend_buffer_t xbuf = ggml_backend_alloc_ctx_tensors(xctx, mbe);

            ggml_init_params gip = { 128 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * gctx = ggml_init(gip);
            ggml_tensor * cur_res = x_in;
            ggml_tensor * cur_act = x_in;
            for (int l = 0; l < 4; ++l) {
                ggml_tensor * up = ggml_mul_mat(gctx, w_up[l], cur_act);
                ggml_tensor * dn = ggml_mul_mat(gctx, w_dn[l], up);
                ggml_tensor * r  = ggml_add(gctx, cur_res, dn);
                cur_res = r;
                if (l < 3) {
                    ggml_tensor * rn = ggml_rms_norm(gctx, r, eps);
                    cur_act = ggml_mul(gctx, rn, gamma[l]);
                } else {
                    cur_act = r;
                }
            }
            ggml_set_output(cur_act);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, cur_act);
            ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(mbe));
            if (!galloc || !ggml_gallocr_alloc_graph(galloc, gf)) {
                if (galloc) { ggml_gallocr_free(galloc); }
                ggml_free(gctx);
                ggml_backend_buffer_free(xbuf);
                ggml_free(xctx);
                res.ok = false;
                break;
            }
            gf->uid = ++next_uid;

            std::mt19937 xrng(0x11223344u ^ (uint32_t) cur_T);
            std::uniform_real_distribution<float> dx(-1.5f, 1.5f);
            std::vector<float> hx((size_t) H * cur_T);
            for (auto & v : hx) { v = dx(xrng); }

            for (int s = 0; s < 3; ++s) {
                ggml_backend_tensor_set(x_in, hx.data(), 0, hx.size() * sizeof(float));
                if (ggml_backend_graph_compute(mbe, gf) != GGML_STATUS_SUCCESS) {
                    res.ok = false;
                    break;
                }
            }
            ggml_backend_synchronize(mbe);
            std::vector<float> y((size_t) H * cur_T);
            if (res.ok) {
                ggml_backend_tensor_get(cur_act, y.data(), 0, y.size() * sizeof(float));
            }
            res.y_by_t.push_back(std::move(y));
            ggml_gallocr_free(galloc);
            ggml_free(gctx);
            ggml_backend_buffer_free(xbuf);
            ggml_free(xctx);
            if (!res.ok) {
                break;
            }
        }

        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        ggml_backend_free(mbe);

        res.fn_launches      = ggml_cuda_ar_fuse_norm_launch_count();
        res.tag3_ar_launches = ggml_cuda_ar_tag3_ar_launch_count();
        res.tag3_fn_launches = ggml_cuda_ar_tag3_fn_launch_count();
        return res;
    };

    // Probe whether live P2P canary passes before running meta P2P arm; if so,
    // pass GGML_CUDA_AR_P2P=2 (require) so silent fallback to host is impossible.
    bool live_p2p_ok = false;
    if (hw_p2p_capable) {
        const int devs[2] = { 0, 1 };
        set_env_var("GGML_CUDA_AR_P2P", "1");
        set_env_var("GGML_CUDA_AR_TAG3", "1");
        set_env_var("GGML_CUDA_AR_FUSE_NORM", "0");
        ggml_cuda_ar_pipeline * p_probe = ggml_cuda_ar_pipeline_init(devs, 2);
        live_p2p_ok = (p_probe != nullptr && ggml_cuda_ar_pipeline_is_p2p(p_probe));
        if (p_probe) { ggml_cuda_ar_pipeline_free(p_probe); }
    }

    watchdog.begin("meta_fuse_tag3", "4layer_mix", 4);
    const MetaRunRes r_stock = run_arm("0", "0", "0");
    const MetaRunRes r_fn    = run_arm("1", "0", "0");
    const MetaRunRes r_t3    = run_arm("0", "1", "0");
    const MetaRunRes r_fnt3  = run_arm("1", "1", "0");
    MetaRunRes r_fnt3_p2p;
    if (live_p2p_ok) {
        r_fnt3_p2p = run_arm("1", "1", "2");
    }
    watchdog.end();

    // 4 shapes x 3 steps = 12 graph runs -> 36 fused boundaries + 12 unfused boundaries (48 total ARs).
    bool stock_ok = r_stock.ok && r_stock.fn_launches == 0 && r_stock.tag3_ar_launches == 0 && r_stock.tag3_fn_launches == 0;
    for (const auto & y : r_stock.y_by_t) {
        float ma = 0.0f;
        for (float v : y) {
            if (!std::isfinite(v)) { stock_ok = false; break; }
            ma = std::max(ma, std::fabs(v));
        }
        if (ma < 1e-3f) { stock_ok = false; }
    }

    auto check_arm = [&](const char * name, const MetaRunRes & r,
                         uint64_t want_fn, uint64_t want_t3_ar, uint64_t want_t3_fn) {
        uint64_t diffs = (r.ok && stock_ok) ? 0 : 1;
        if (r.fn_launches != want_fn || r.tag3_ar_launches != want_t3_ar || r.tag3_fn_launches != want_t3_fn) {
            diffs += 1;
        }
        if (r.ok && stock_ok && r.y_by_t.size() == r_stock.y_by_t.size()) {
            for (size_t i = 0; i < r.y_by_t.size(); ++i) {
                diffs += count_bitdiffs(r.y_by_t[i], r_stock.y_by_t[i], name, true);
            }
        }
        std::printf("UNIT meta_fuse_tag3 arm %s fn=%llu/%llu t3_ar=%llu/%llu t3_fn=%llu/%llu bitdiff %llu %s\n",
                    name,
                    (unsigned long long) r.fn_launches,      (unsigned long long) want_fn,
                    (unsigned long long) r.tag3_ar_launches, (unsigned long long) want_t3_ar,
                    (unsigned long long) r.tag3_fn_launches, (unsigned long long) want_t3_fn,
                    (unsigned long long) diffs, diffs == 0 ? "PASS" : "FAIL");
        std::fflush(stdout);
        total_diffs += diffs;
    };

    check_arm("fuse_only",       r_fn,   36,  0,  0);
    check_arm("tag3_host",       r_t3,    0, 48,  0);
    check_arm("fuse_tag3_host",  r_fnt3, 36, 12, 36);
    if (live_p2p_ok) {
        check_arm("fuse_tag3_p2p", r_fnt3_p2p, 36, 12, 36);
    } else if (hw_p2p_capable) {
        std::printf("SKIP meta_fuse_tag3_p2p (P2P canary declined)\n");
    }

    set_env_var("GGML_CUDA_AR_P2P", nullptr);
    set_env_var("GGML_CUDA_AR_Q8", nullptr);
    set_env_var("GGML_CUDA_AR_TAGGED", nullptr);
    set_env_var("GGML_CUDA_AR_LOCKSTEP", nullptr);
    set_env_var("GGML_CUDA_TS_AR_POOL", nullptr);
    set_env_var("GGML_CUDA_AR_FUSE_NORM", nullptr);
    set_env_var("GGML_CUDA_AR_TAG3", nullptr);
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_RMS_NORM_VEC", nullptr);
    return total_diffs;
}

static __global__ void k_gate(const volatile uint32_t * open_flag, uint64_t max_ns) {
    uint64_t t0 = 0, t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        __nanosleep(1000);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (*open_flag == 0 && t - t0 < max_ns);
}

static uint64_t test_timeout_control(
        ggml_backend_t be[2], cudaStream_t streams[2], const uint64_t cycles_per_us[2],
        uint64_t * d_skew_sink[2], HangWatchdog & watchdog) {
    const int devs[2] = { 0, 1 };
    uint64_t fails = 0;

    uint32_t * h_gate = nullptr;
    CUDA_CK(cudaSetDevice(1));
    CUDA_CK(cudaHostAlloc(reinterpret_cast<void **>(&h_gate), 64, cudaHostAllocPortable | cudaHostAllocMapped));
    uint32_t * d_gate = nullptr;
    CUDA_CK(cudaHostGetDevicePointer(reinterpret_cast<void **>(&d_gate), h_gate, 0));

    for (int arm_i = 0; arm_i < 3; ++arm_i) {
        const bool ls = (arm_i == 1);
        const bool mp = (arm_i == 2);
        const char * arm = mp ? "mapped" : (ls ? "lockstep" : "stock");
        set_env_var("GGML_CUDA_AR_LOCKSTEP", ls ? "1" : "0");
        set_env_var("GGML_CUDA_AR_MAPPED", mp ? "1" : "0");
        set_env_var("GGML_CUDA_AR_P2P", "0");
        set_env_var("GGML_CUDA_AR_Q8", "0");
        set_env_var("GGML_CUDA_TS_AR_POOL", "0");
        set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "0");
        set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
        set_env_var("GGML_CUDA_AR_TIMEOUT_MS", nullptr);
        ggml_cuda_ar_pipeline * p_ref = ggml_cuda_ar_pipeline_init(devs, 2);
        set_env_var("GGML_CUDA_AR_TIMEOUT_MS", "200");
        ggml_cuda_ar_pipeline * p_to = ggml_cuda_ar_pipeline_init(devs, 2);
        set_env_var("GGML_CUDA_AR_TIMEOUT_MS", nullptr);
        if (!p_ref || !p_to) {
            std::fprintf(stderr, "FAIL: timeout-control %s pipeline init\n", arm);
            ggml_cuda_ar_pipeline_free(p_to);
            ggml_cuda_ar_pipeline_free(p_ref);
            set_env_var("GGML_CUDA_AR_MAPPED", nullptr);
            set_env_var("GGML_CUDA_AR_LOCKSTEP", nullptr);
            return fails + 1;
        }

        // Positive arm.
        {
            ChainBuffers cb(be, 120, 5120);
            std::vector<uint64_t> skew(cb.n_ar, 0);
            for (int k = 0; k < cb.n_ar; k += 7) {
                skew[k] = 20000ull * cycles_per_us[1];
            }
            std::vector<float> out_ref[2], out_to[2];
            fill_full_range(cb, streams, 20261201u);
            watchdog.begin(arm, "timeout-pos", cb.n_ar);
            cb.reset_work(streams);
            run_eager_chain(p_ref, be, cb, streams, 1, &skew, d_skew_sink);
            cb.download_work(out_ref, streams);
            cb.reset_work(streams);
            run_eager_chain(p_to, be, cb, streams, 1, &skew, d_skew_sink);
            cb.download_work(out_to, streams);
            watchdog.end();
            const uint64_t d = count_bitdiffs(out_to[0], out_ref[0], "timeout-pos-g0", true) +
                               count_bitdiffs(out_to[1], out_ref[1], "timeout-pos-g1", true) +
                               count_bitdiffs(out_to[0], out_to[1], "timeout-pos-g0g1", true);
            const uint32_t err = ggml_cuda_ar_pipeline_error(p_to);
            std::printf("TIMEOUT_POS %s n 120 bitdiff %llu err 0x%x %s\n", arm,
                        (unsigned long long) d, err, (d == 0 && err == 0) ? "PASS" : "FAIL");
            fails += (d != 0 || err != 0) ? 1 : 0;
        }

        // Negative control: GPU1 never arrives while the gate is closed.
        {
            ChainBuffers cb(be, 1, 5120);
            fill_full_range(cb, streams, 20261202u);
            cb.reset_work(streams);
            sync_both(streams);
            *(volatile uint32_t *) h_gate = 0;
            CUDA_CK(cudaSetDevice(1));
            k_gate<<<1, 1, 0, streams[1]>>>(d_gate, 30ull * 1000000000ull);
            CUDA_CK(cudaGetLastError());

            watchdog.begin(arm, "timeout-neg", 1);
            const auto t0 = std::chrono::steady_clock::now();
            ggml_tensor * pair[2] = { cb.t[0][0], cb.t[1][0] };
            if (!ggml_cuda_ar_allreduce(p_to, be, pair)) {
                std::fprintf(stderr, "FAIL: timeout-control %s allreduce returned false\n", arm);
                return fails + 1;
            }
            // GPU0 must come back on its own; poll so a hang is measured, not waited out.
            CUDA_CK(cudaSetDevice(0));
            cudaError_t q = cudaErrorNotReady;
            double ms0 = 0.0;
            while ((q = cudaStreamQuery(streams[0])) == cudaErrorNotReady && ms0 < 10000.0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                ms0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            ms0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const uint32_t err_closed = ggml_cuda_ar_pipeline_error(p_to);
            *(volatile uint32_t *) h_gate = 1;
            CUDA_CK(cudaSetDevice(1));
            CUDA_CK(cudaStreamSynchronize(streams[1]));
            watchdog.end();
            const uint32_t err_open = ggml_cuda_ar_pipeline_error(p_to);
            const uint32_t want     = mp ? (1u << 16) : ((ls || ggml_cuda_ar_pipeline_is_p2p(p_to)) ? (1u << 8) : 1u); // rank 0 only
            const bool ok = q == cudaSuccess && ms0 >= 150.0 && ms0 < 2000.0 && err_closed == want && err_open == want;
            std::printf("TIMEOUT_NEG %s gpu0_return_ms %.1f (bound 200, 150..2000) err_closed 0x%x err_after_release 0x%x want 0x%x %s\n",
                        arm, ms0, err_closed, err_open, want, ok ? "PASS" : "FAIL");
            fails += ok ? 0 : 1;
        }
        std::fflush(stdout);

        ggml_cuda_ar_pipeline_free(p_to);
        ggml_cuda_ar_pipeline_free(p_ref);
    }

    CUDA_CK(cudaFreeHost(h_gate));
    set_env_var("GGML_CUDA_AR_MAPPED", nullptr);
    set_env_var("GGML_CUDA_AR_LOCKSTEP", nullptr);
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", nullptr);
    return fails;
}

// Verify whole-step in-graph zero-copy mapped-host AllReduce (GGML_CUDA_AR_MAPPED=1/2):
//   - default-OFF verification;
//   - 0-ULP / bit-exact sums vs host-staged stock reference across all 18 shapes
//     T = {1, 2, 4, 8, 16, 64} x H = {2048, 4096, 5120} (including 1.25 MiB multi-chunk!),
//     both eager and inside CUDA Graph capture + 100+ replays with ZERO capture_begin hooks;
//   - single-AR graph (n_ar=1), odd graph (n_ar=3), half-sync Qwen27B (n_ar=64), full (n_ar=128);
//   - injected ~500 us skew, zero-sync eager <-> graph mixing, F32/BF16-wire/F16/BF16 types,
//     and inactive shard zeroing.
static uint64_t test_mapped_ingraph(
        ggml_backend_t be[2],
        cudaStream_t   streams[2],
        HangWatchdog & watchdog,
        int            timing_iters,
        const uint64_t cycles_per_us[2],
        uint64_t     * d_skew_sink[2]) {
    const int devs[2] = { 0, 1 };
    uint64_t total_diffs = 0;

    // 0) Default-OFF check: GGML_CUDA_AR_MAPPED unset must NOT engage mapped mode.
    set_env_var("GGML_CUDA_AR_MAPPED", nullptr);
    set_env_var("GGML_CUDA_AR_P2P", "0");
    set_env_var("GGML_CUDA_AR_Q8", "0");
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
    set_env_var("GGML_CUDA_TS_AR_POOL", "0");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "0");
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
    ggml_cuda_ar_pipeline * p_ref = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_ref || ggml_cuda_ar_pipeline_is_mapped(p_ref)) {
        std::fprintf(stderr, "FAIL: mapped default-OFF check failed (is_mapped=%d)\n",
                     p_ref ? (int) ggml_cuda_ar_pipeline_is_mapped(p_ref) : -1);
        ggml_cuda_ar_pipeline_free(p_ref);
        return 1;
    }

    // Opt-in mapped pipeline (GGML_CUDA_AR_MAPPED=1 with P2P=0, exact FP32 wire, default copy threshold).
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_MAPPED", "1");
    ggml_cuda_ar_pipeline * p_map = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_map || !ggml_cuda_ar_pipeline_is_mapped(p_map)) {
        std::fprintf(stderr, "FAIL: GGML_CUDA_AR_MAPPED=1 pipeline init failed\n");
        ggml_cuda_ar_pipeline_free(p_map);
        ggml_cuda_ar_pipeline_free(p_ref);
        set_env_var("GGML_CUDA_AR_MAPPED", nullptr);
        return 1;
    }

    // Helper: capture raw CUDA graphs on both compute streams WITHOUT lockstep_capture_begin/end.
    auto capture_raw_graph = [&](
            ggml_cuda_ar_pipeline * p,
            ChainBuffers          & cb,
            int                     skew_dev,
            const std::vector<uint64_t> * skew_cycles,
            cudaGraph_t             graphs[2],
            cudaGraphExec_t         execs[2]) {
        sync_both(streams);
        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaStreamBeginCapture(streams[d], cudaStreamCaptureModeRelaxed));
        }
        run_eager_chain(p, be, cb, streams, skew_dev, skew_cycles, d_skew_sink);
        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaStreamEndCapture(streams[d], &graphs[d]));
#if CUDART_VERSION >= 12000
            CUDA_CK(cudaGraphInstantiate(&execs[d], graphs[d], 0));
#else
            CUDA_CK(cudaGraphInstantiate(&execs[d], graphs[d], nullptr, nullptr, 0));
#endif
        }
    };

    // 1) All 18 required shapes: T={1,2,4,8,16,64} x H={2048,4096,5120}, eager + CUDA graph (104 replays each!).
    const int Ts[] = { 1, 2, 4, 8, 16, 64 };
    const int Hs[] = { 2048, 4096, 5120 };
    uint64_t shape_diffs = 0;
    for (int T : Ts) {
        for (int H : Hs) {
            const int count = T * H;
            // Test n_ar=1 for largest multi-chunk shape (proves 1-AR graph & multi-chunk capture!) and n_ar=3 (odd) for smaller shapes.
            const int n_ar = (count >= 262144) ? 1 : 3;
            ChainBuffers cb(be, n_ar, count, GGML_TYPE_F32);
            cudaGraph_t graphs[2] = {};
            cudaGraphExec_t execs[2] = {};
            capture_raw_graph(p_map, cb, -1, nullptr, graphs, execs);

            // 1a) Full-range 1-step exactness (eager + graph) vs host-staged stock reference.
            fill_full_range(cb, streams, 0x4D000000u ^ (uint32_t) (T * 7919 + H));
            std::vector<float> ref[2], out_e[2], out_g[2];

            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "T%d_H%d", T, H);

            watchdog.begin("MAP_ref", lbl, n_ar);
            cb.reset_work(streams); sync_both(streams);
            run_eager_chain(p_ref, be, cb, streams, -1, nullptr, d_skew_sink);
            sync_both(streams);
            watchdog.end();
            cb.download_work(ref, streams);

            watchdog.begin("MAP_eager", lbl, n_ar);
            cb.reset_work(streams); sync_both(streams);
            run_eager_chain(p_map, be, cb, streams, -1, nullptr, d_skew_sink);
            sync_both(streams);
            watchdog.end();
            cb.download_work(out_e, streams);

            watchdog.begin("MAP_graph1", lbl, n_ar);
            cb.reset_work(streams); sync_both(streams);
            launch_graph_pair(execs, streams);
            sync_both(streams);
            watchdog.end();
            cb.download_work(out_g, streams);

            uint64_t d_case = 0;
            d_case += count_bitdiffs(out_e[0], ref[0], "map_eager_dev0", true);
            d_case += count_bitdiffs(out_e[1], ref[0], "map_eager_dev1", true);
            d_case += count_bitdiffs(out_g[0], ref[0], "map_graph1_dev0", true);
            d_case += count_bitdiffs(out_g[1], ref[0], "map_graph1_dev1", true);

            // 1b) 104 back-to-back un-synced CUDA graph replays (2 batches x 52 doublings = 104 replays).
            fill_stress_batch(cb, streams, 0x4D100000u ^ (uint32_t) (T * 3571 + H));
            cb.reset_work(streams); sync_both(streams);
            run_eager_chain(p_ref, be, cb, streams, -1, nullptr, d_skew_sink);
            sync_both(streams);
            cb.download_work(ref, streams);

            const int batch_reps = 52;
            std::vector<float> expected(ref[0].size());
            for (size_t i = 0; i < ref[0].size(); ++i) {
                expected[i] = std::ldexp(ref[0][i], batch_reps - 1);
            }
            for (int b = 0; b < 2; ++b) {
                watchdog.begin("MAP_graph104", lbl, n_ar);
                cb.reset_work(streams); sync_both(streams);
                for (int r = 0; r < batch_reps; ++r) {
                    launch_graph_pair(execs, streams);
                }
                sync_both(streams);
                watchdog.end();
                cb.download_work(out_g, streams);
                d_case += count_bitdiffs(out_g[0], expected, "map_graph104_dev0", b == 0);
                d_case += count_bitdiffs(out_g[1], expected, "map_graph104_dev1", b == 0);
            }

            for (int d = 0; d < 2; ++d) {
                CUDA_CK(cudaSetDevice(d));
                CUDA_CK(cudaGraphExecDestroy(execs[d]));
                CUDA_CK(cudaGraphDestroy(graphs[d]));
            }
            shape_diffs += d_case;
        }
    }
    total_diffs += shape_diffs;
    std::printf("UNIT mapped_shapes_18 T=1..64 H=2048..5120 graph_replays=104 bitdiff %llu hangs 0\n",
                (unsigned long long) shape_diffs);
    std::fflush(stdout);

    // 2) Whole-step Qwen 27B chains (n_ar=64 half-sync & n_ar=128 full-sync, H=5120) with skew + zero-sync eager<->graph mix + timing.
    for (int n_ar : { 64, 128 }) {
        const int count = 5120;
        ChainBuffers cb(be, n_ar, count, GGML_TYPE_F32);
        ChainBuffers cb_e(be, 1, count, GGML_TYPE_F32);
        std::vector<uint64_t> skew(n_ar, 0);
        for (int k = 0; k < n_ar; k += 7) {
            skew[k] = 450u * cycles_per_us[1];
        }
        cudaGraph_t graphs[2] = {};
        cudaGraphExec_t execs[2] = {};
        capture_raw_graph(p_map, cb, 1, &skew, graphs, execs);

        fill_stress_batch(cb, streams, 0x4D200000u + (uint32_t) n_ar);
        fill_stress_batch(cb_e, streams, 0x4D300000u + (uint32_t) n_ar);
        std::vector<float> ref_g[2], ref_e[2], out_g[2], out_e[2];
        cb.reset_work(streams); cb_e.reset_work(streams); sync_both(streams);
        run_eager_chain(p_ref, be, cb, streams, -1, nullptr, d_skew_sink);
        run_eager_chain(p_ref, be, cb_e, streams, -1, nullptr, d_skew_sink);
        sync_both(streams);
        cb.download_work(ref_g, streams); cb_e.download_work(ref_e, streams);

        // Interleave 20 rounds of (1 eager AR + 1 captured whole-step graph) with ZERO host sync!
        const int rounds = 20;
        watchdog.begin("MAP_skew_mix", "20KiB", n_ar);
        cb.reset_work(streams); cb_e.reset_work(streams); sync_both(streams);
        for (int r = 0; r < rounds; ++r) {
            ggml_tensor * epair[2] = { cb_e.t[0][0], cb_e.t[1][0] };
            if (!ggml_cuda_ar_allreduce(p_map, be, epair)) {
                std::fprintf(stderr, "FAIL: mapped eager mix returned false\n");
                total_diffs += 1;
                break;
            }
            launch_graph_pair(execs, streams);
        }
        sync_both(streams);
        watchdog.end();
        cb.download_work(out_g, streams); cb_e.download_work(out_e, streams);

        std::vector<float> exp_g(ref_g[0].size()), exp_e(ref_e[0].size());
        for (size_t i = 0; i < exp_g.size(); ++i) { exp_g[i] = std::ldexp(ref_g[0][i], rounds - 1); }
        for (size_t i = 0; i < exp_e.size(); ++i) { exp_e[i] = std::ldexp(ref_e[0][i], rounds - 1); }
        uint64_t dm = 0;
        dm += count_bitdiffs(out_g[0], exp_g, "map_mix_g_dev0", true);
        dm += count_bitdiffs(out_g[1], exp_g, "map_mix_g_dev1", true);
        dm += count_bitdiffs(out_e[0], exp_e, "map_mix_e_dev0", true);
        dm += count_bitdiffs(out_e[1], exp_e, "map_mix_e_dev1", true);
        total_diffs += dm;

        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaGraphExecDestroy(execs[d]));
            CUDA_CK(cudaGraphDestroy(graphs[d]));
        }

        // Unskewed timing: stock vs mapped eager vs mapped CUDA graph.
        capture_raw_graph(p_map, cb, -1, nullptr, graphs, execs);
        auto bench_us = [&](const char * nm, auto && fn) -> double {
            for (int w = 0; w < 5; ++w) {
                watchdog.begin(nm, "20KiB", n_ar);
                cb.reset_work(streams); sync_both(streams);
                fn();
                sync_both(streams);
                watchdog.end();
            }
            std::vector<double> s;
            s.reserve(timing_iters);
            for (int it = 0; it < timing_iters; ++it) {
                watchdog.begin(nm, "20KiB", n_ar);
                cb.reset_work(streams); sync_both(streams);
                const auto t0 = std::chrono::steady_clock::now();
                fn();
                sync_both(streams);
                const auto t1 = std::chrono::steady_clock::now();
                watchdog.end();
                s.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            std::sort(s.begin(), s.end());
            return s[s.size() / 2];
        };
        const double stk_us = bench_us("MAP_stk", [&]() { run_eager_chain(p_ref, be, cb, streams, -1, nullptr, d_skew_sink); });
        const double map_e_us = bench_us("MAP_eag", [&]() { run_eager_chain(p_map, be, cb, streams, -1, nullptr, d_skew_sink); });
        const double map_g_us = bench_us("MAP_grp", [&]() { launch_graph_pair(execs, streams); });
        std::printf("ARBENCH MAPPED 20KiB n %d stock_us %.2f mapped_eager_us %.2f mapped_graph_us %.2f graph_vs_stock %.2fx bitdiff %llu hangs 0\n",
                    n_ar, stk_us, map_e_us, map_g_us, map_g_us > 0.0 ? stk_us / map_g_us : 0.0, (unsigned long long) dm);
        std::fflush(stdout);

        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaGraphExecDestroy(execs[d]));
            CUDA_CK(cudaGraphDestroy(graphs[d]));
        }
    }

    // 3) Wire types (F32->BF16, F16, BF16) + odd tail (4099) + inactive shard zeroing.
    {
        struct MapWireCase { const char * name; ggml_type type; const char * bf16_thresh; int count; };
        const MapWireCase wcs[] = {
            { "F32_bf16wire_odd", GGML_TYPE_F32,  "1", 4099 },
            { "F16_native_odd",   GGML_TYPE_F16,  "0", 4099 },
            { "BF16_native_odd",  GGML_TYPE_BF16, "0", 4099 },
        };
        uint64_t wd = 0;
        for (const auto & wc : wcs) {
            set_env_var("GGML_CUDA_AR_P2P", "0");
            set_env_var("GGML_CUDA_AR_Q8", "0");
            set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
            set_env_var("GGML_CUDA_TS_AR_POOL", "0");
            set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", wc.bf16_thresh);
            set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
            set_env_var("GGML_CUDA_AR_MAPPED", "0");
            ggml_cuda_ar_pipeline * pa = ggml_cuda_ar_pipeline_init(devs, 2);
            set_env_var("GGML_CUDA_AR_MAPPED", "1");
            ggml_cuda_ar_pipeline * pm = ggml_cuda_ar_pipeline_init(devs, 2);
            if (!pa || !pm || !ggml_cuda_ar_pipeline_is_mapped(pm)) {
                ggml_cuda_ar_pipeline_free(pm);
                ggml_cuda_ar_pipeline_free(pa);
                wd += 1;
                continue;
            }
            ChainBuffers cb(be, 3, wc.count, wc.type);
            fill_typed_batch(cb, streams, 0x4D400000u ^ (uint32_t) (wc.type * 53 + wc.count));
            cb.t[1][0]->flags &= ~GGML_TENSOR_FLAG_COMPUTE; // also exercise inactive shard zeroing
            std::vector<uint8_t> rbytes[2], mbytes[2];
            cb.reset_work(streams); sync_both(streams);
            run_eager_chain(pa, be, cb, streams, -1, nullptr, d_skew_sink);
            sync_both(streams);
            cb.download_work_bytes(rbytes, streams);

            cb.reset_work(streams); sync_both(streams);
            run_eager_chain(pm, be, cb, streams, -1, nullptr, d_skew_sink);
            sync_both(streams);
            cb.download_work_bytes(mbytes, streams);
            wd += count_byte_elem_diffs(mbytes[0], rbytes[0], cb.elem_bytes, wc.name, true);
            wd += count_byte_elem_diffs(mbytes[1], rbytes[0], cb.elem_bytes, wc.name, true);

            ggml_cuda_ar_pipeline_free(pm);
            ggml_cuda_ar_pipeline_free(pa);
        }
        // 3b) Regression: GGML_CUDA_AR_MAPPED=1 + GGML_CUDA_AR_Q8=1 inside CUDA Graph capture
        // must remain graph-safe (no host-sync abort or slot corruption) and match exact FP32 sum.
        {
            set_env_var("GGML_CUDA_AR_P2P", "0");
            set_env_var("GGML_CUDA_AR_Q8", "1");
            set_env_var("GGML_CUDA_AR_Q8_THRESHOLD", "16");
            set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
            set_env_var("GGML_CUDA_TS_AR_POOL", "0");
            set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "0");
            set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
            set_env_var("GGML_CUDA_AR_MAPPED", "1");
            ggml_cuda_ar_pipeline * pm_q8 = ggml_cuda_ar_pipeline_init(devs, 2);
            if (!pm_q8 || !ggml_cuda_ar_pipeline_is_mapped(pm_q8)) {
                ggml_cuda_ar_pipeline_free(pm_q8);
                wd += 1;
            } else {
                ChainBuffers cb_mq(be, 2, 327680, GGML_TYPE_F32); // 2 x 1.25 MiB (multi-chunk!)
                cudaGraph_t mg[2] = {};
                cudaGraphExec_t me[2] = {};
                capture_raw_graph(pm_q8, cb_mq, -1, nullptr, mg, me);
                fill_full_range(cb_mq, streams, 0x4D500001u);
                std::vector<float> ref_mq[2], out_mq[2];
                cb_mq.reset_work(streams); sync_both(streams);
                run_eager_chain(p_ref, be, cb_mq, streams, -1, nullptr, d_skew_sink);
                sync_both(streams);
                cb_mq.download_work(ref_mq, streams);

                cb_mq.reset_work(streams); sync_both(streams);
                launch_graph_pair(me, streams);
                sync_both(streams);
                cb_mq.download_work(out_mq, streams);
                wd += count_bitdiffs(out_mq[0], ref_mq[0], "map_q8_capture_dev0", true);
                wd += count_bitdiffs(out_mq[1], ref_mq[0], "map_q8_capture_dev1", true);
                for (int d = 0; d < 2; ++d) {
                    CUDA_CK(cudaSetDevice(d));
                    CUDA_CK(cudaGraphExecDestroy(me[d]));
                    CUDA_CK(cudaGraphDestroy(mg[d]));
                }
                ggml_cuda_ar_pipeline_free(pm_q8);
            }
            set_env_var("GGML_CUDA_AR_Q8_THRESHOLD", nullptr);
        }
        total_diffs += wd;
        std::printf("UNIT mapped_wire_types_odd_inactive_q8cap bitdiff %llu\n", (unsigned long long) wd);
        std::fflush(stdout);
    }

    ggml_cuda_ar_pipeline_free(p_map);
    ggml_cuda_ar_pipeline_free(p_ref);
    set_env_var("GGML_CUDA_AR_MAPPED", nullptr);
    set_env_var("GGML_CUDA_AR_P2P", nullptr);
    set_env_var("GGML_CUDA_AR_Q8", nullptr);
    set_env_var("GGML_CUDA_AR_LOCKSTEP", nullptr);
    set_env_var("GGML_CUDA_TS_AR_POOL", nullptr);
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", nullptr);
    return total_diffs;
}

// ---------------------------------------------------------------------------
// Idea 5a: Layout-matched L2 weight pre-warm during AllReduce (--l2pf)
// ---------------------------------------------------------------------------
static __global__ void k_l2_flush(uint4 * buf, size_t n_vec, uint32_t seed) {
    const size_t gtid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t gnt  = (size_t) gridDim.x * blockDim.x;
    const uint4 v = make_uint4(seed, seed ^ 1u, seed ^ 2u, seed ^ 3u);
    for (size_t i = gtid; i < n_vec; i += gnt) {
        buf[i] = v;
    }
}

struct L2PfWeightFixture {
    ggml_context *        ctx[2]    = {};
    ggml_context *        cg_ctx[2] = {};
    ggml_cgraph  *        cg[2]     = {};
    ggml_backend_buffer_t buf[2]    = {};
    ggml_tensor *         w[2]      = {};
    ggml_tensor *         x[2]      = {};
    ggml_tensor *         mm[2]     = {};

    L2PfWeightFixture(ggml_backend_t be[2], ggml_type wtype, int64_t K, int64_t M, int64_t T) {
        const size_t mem    = 16 * ggml_tensor_overhead();
        const size_t cg_mem = ggml_graph_overhead_custom(8, false) + 8 * ggml_tensor_overhead();
        std::vector<float> h_x((size_t) K * (size_t) T, 0.05f);
        for (int d = 0; d < 2; ++d) {
            ggml_init_params ip = { mem, nullptr, true };
            ctx[d] = ggml_init(ip);
            w[d]   = ggml_new_tensor_2d(ctx[d], wtype, K, M);
            x[d]   = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, K, T);
            mm[d]  = ggml_mul_mat(ctx[d], w[d], x[d]);
            mm[d]->flags |= GGML_TENSOR_FLAG_COMPUTE;
            buf[d] = ggml_backend_alloc_ctx_tensors(ctx[d], be[d]);
            if (!buf[d]) {
                std::fprintf(stderr, "FAIL: L2PfWeightFixture alloc failed on dev %d\n", d);
                std::_Exit(1);
            }
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaMemset(w[d]->data, 0x3c, ggml_nbytes(w[d])));
            ggml_backend_tensor_set(x[d], h_x.data(), 0, h_x.size() * sizeof(float));

            ggml_init_params gip = { cg_mem, nullptr, true };
            cg_ctx[d] = ggml_init(gip);
            cg[d]     = ggml_new_graph_custom(cg_ctx[d], 8, false);
            ggml_build_forward_expand(cg[d], mm[d]);
        }
    }

    ~L2PfWeightFixture() {
        for (int d = 0; d < 2; ++d) {
            if (cg_ctx[d]) { ggml_free(cg_ctx[d]); }
            if (buf[d])    { ggml_backend_buffer_free(buf[d]); }
            if (ctx[d])    { ggml_free(ctx[d]); }
        }
    }
};

static double stats_median(std::vector<double> v) {
    if (v.empty()) { return 0.0; }
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static uint64_t test_l2pf(
        ggml_backend_t be[2],
        cudaStream_t   streams[2],
        HangWatchdog & watchdog,
        int            timing_iters,
        const uint64_t cycles_per_us[2],
        uint64_t     * d_skew_sink[2]) {
    const int devs[2] = { 0, 1 };
    uint64_t total_diffs = 0;

    set_env_var("GGML_CUDA_AR_P2P", "0");
    set_env_var("GGML_CUDA_AR_Q8", "0");
    set_env_var("GGML_CUDA_AR_TAGGED", "0");
    set_env_var("GGML_CUDA_TS_AR_POOL", "0");
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "8388608");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "1");

    // Verify default-OFF invariant: unset GGML_CUDA_AR_L2PF must have l2pf == false.
    set_env_var("GGML_CUDA_AR_L2PF", nullptr);
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
    ggml_cuda_ar_pipeline * p_def = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_def || ggml_cuda_ar_pipeline_is_l2pf(p_def)) {
        std::fprintf(stderr, "FAIL: AR_L2PF must be OFF by default\n");
        ggml_cuda_ar_pipeline_free(p_def);
        return 1;
    }
    ggml_cuda_ar_pipeline_free(p_def);

    L2PfWeightFixture fix_ait3(be, GGML_TYPE_AIT3,   5120, 8192, 8); // ~15.9 MB -> AIT_WARP_STRIDED
    L2PfWeightFixture fix_ai5u(be, GGML_TYPE_AIT5_U, 5120, 5120, 8); // ~17.2 MB -> CONTIG
    L2PfWeightFixture fix_sml (be, GGML_TYPE_AIT3,   1024, 1024, 1); // ~0.4 MB  -> CONTIG full-fit

    // Direct planner unit assertions: prove layout selection, warp parity, exact byte size, and extra blocks.
    const size_t budget0 = ggml_cuda_ar_l2pf_budget_bytes(0);
    const int    extra0  = ggml_cuda_ar_l2pf_extra_blocks(0, 8);
    {
        uint64_t plan_fails = 0;
        if (budget0 < 128u || extra0 <= 0) {
            std::fprintf(stderr, "FAIL: l2pf budget0=%zu extra0=%d\n", budget0, extra0);
            plan_fails++;
        }
        ggml_cuda_ar_l2pf_desc d_ait3{}, d_ai5u{}, d_sml{}, d_null{};
        const bool ok_ait3 = ggml_cuda_ar_l2pf_plan(0, be[0], fix_ait3.mm[0], budget0, &d_ait3);
        const bool ok_ai5u = ggml_cuda_ar_l2pf_plan(0, be[0], fix_ai5u.mm[0], budget0, &d_ai5u);
        const bool ok_sml  = ggml_cuda_ar_l2pf_plan(0, be[0], fix_sml.mm[0],  budget0, &d_sml);
        const bool ok_null = ggml_cuda_ar_l2pf_plan(0, be[0], nullptr,        budget0, &d_null);
        const int  exp_w   = ggml_cuda_ait_mmv_dispatch_warps(0, 8192, 5120, 8, 3, 0);
        if (!ok_ait3 || d_ait3.mode != GGML_CUDA_AR_L2PF_AIT_WARP_STRIDED ||
            d_ait3.total_warps != exp_w || exp_w <= 0 || d_ait3.warp_lines < 1 ||
            (size_t) d_ait3.items * (size_t) d_ait3.chunk_stride != ggml_nbytes(fix_ait3.w[0])) {
            std::fprintf(stderr, "FAIL: l2pf plan ait3 mismatch (ok=%d mode=%u warps=%d/%d lines=%d)\n",
                         (int) ok_ait3, (unsigned) d_ait3.mode, d_ait3.total_warps, exp_w, d_ait3.warp_lines);
            plan_fails++;
        }
        if (!ok_ai5u || d_ai5u.mode != GGML_CUDA_AR_L2PF_CONTIG || d_ai5u.budget_bytes != budget0) {
            std::fprintf(stderr, "FAIL: l2pf plan ai5u mismatch (ok=%d mode=%u budget=%zu/%zu)\n",
                         (int) ok_ai5u, (unsigned) d_ai5u.mode, d_ai5u.budget_bytes, budget0);
            plan_fails++;
        }
        const size_t sml_exp = std::min<size_t>(budget0, ggml_nbytes(fix_sml.w[0])) & ~(size_t) 127u;
        if (!ok_sml || d_sml.mode != GGML_CUDA_AR_L2PF_CONTIG || d_sml.budget_bytes != sml_exp) {
            std::fprintf(stderr, "FAIL: l2pf plan small mismatch (ok=%d mode=%u budget=%zu/%zu)\n",
                         (int) ok_sml, (unsigned) d_sml.mode, d_sml.budget_bytes, sml_exp);
            plan_fails++;
        }
        if (ok_null || d_null.mode != GGML_CUDA_AR_L2PF_NONE) {
            std::fprintf(stderr, "FAIL: l2pf plan null should fail (ok=%d mode=%u)\n",
                         (int) ok_null, (unsigned) d_null.mode);
            plan_fails++;
        }
        std::printf("UNIT l2pf_plan budget_kib %zu extra_blocks %d ait3_warps %d ait3_lines %d fails %llu\n",
                    budget0 >> 10, extra0, d_ait3.total_warps, d_ait3.warp_lines, (unsigned long long) plan_fails);
        total_diffs += plan_fails;
    }

    // Unit bit-exactness across stock, lockstep (eager + CUDA graph), multi-chunk, P2P, and skew.
    std::mt19937_64 rng(20261210u);
    for (int mode = 0; mode < 3; ++mode) { // 0=stock, 1=lockstep, 2=p2p(auto)
        const bool is_ls  = (mode == 1);
        const bool is_p2p = (mode == 2);
        set_env_var("GGML_CUDA_AR_P2P",      is_p2p ? "1" : "0");
        set_env_var("GGML_CUDA_AR_LOCKSTEP", is_ls  ? "1" : "0");
        set_env_var("GGML_CUDA_AR_L2PF", "0");
        ggml_cuda_ar_pipeline * p_base = ggml_cuda_ar_pipeline_init(devs, 2);
        set_env_var("GGML_CUDA_AR_L2PF", "1");
        ggml_cuda_ar_pipeline * p_pf   = ggml_cuda_ar_pipeline_init(devs, 2);
        if (!p_base || !p_pf || !ggml_cuda_ar_pipeline_is_l2pf(p_pf)) {
            std::fprintf(stderr, "FAIL: test_l2pf pipeline init failed (mode=%d)\n", mode);
            ggml_cuda_ar_pipeline_free(p_base);
            ggml_cuda_ar_pipeline_free(p_pf);
            return total_diffs + 1;
        }

        struct Case { const char * name; ggml_tensor ** next_mm; int count; int n_ar; };
        const Case cases[] = {
            { "ait3_strided_80k",  fix_ait3.mm, 20480,  8 },
            { "ait3_strided_160k", fix_ait3.mm, 40960,  3 },
            { "ai5u_contig_160k",  fix_ai5u.mm, 40960,  8 },
            { "ait3_small_20k",    fix_sml.mm,  5120,   5 },
            { "multichunk_1.2M",   fix_ait3.mm, 600000, 2 }, // > 1 MiB BF16 wire -> 2 chunks (exercises is_last_chunk)
            { "null_fallback_odd", nullptr,     4099,   3 },
        };

        for (const auto & c : cases) {
            if (is_p2p && c.count > 100000) {
                continue;
            }
            ChainBuffers cb(be, c.n_ar, c.count, GGML_TYPE_F32);
            fill_typed_batch(cb, streams, 0x5a000000u ^ (uint32_t) (c.count * 17 + mode * 31 + c.n_ar));
            std::vector<uint64_t> skew((size_t) c.n_ar, 0);
            for (auto & s : skew) { s = (rng() % 300) * cycles_per_us[1]; }

            std::vector<float> ref[2], out[2];
            cb.reset_work(streams); sync_both(streams);
            watchdog.begin("l2pf_ref", c.name, c.n_ar);
            run_eager_chain(p_base, be, cb, streams, -1, nullptr, d_skew_sink);
            sync_both(streams);
            watchdog.end();
            cb.download_work(ref, streams);

            cb.reset_work(streams); sync_both(streams);
            watchdog.begin("l2pf_run", c.name, c.n_ar);
            for (int k = 0; k < c.n_ar; ++k) {
                if (skew[k] > 0) {
                    CUDA_CK(cudaSetDevice(1));
                    k_skew_delay<<<1, 1, 0, streams[1]>>>(skew[k], d_skew_sink[1]);
                }
                ggml_tensor * pair[2] = { cb.t[0][k], cb.t[1][k] };
                if (!ggml_cuda_ar_allreduce_l2pf(p_pf, be, pair, c.next_mm)) {
                    std::fprintf(stderr, "FAIL: ggml_cuda_ar_allreduce_l2pf returned false\n");
                    std::_Exit(1);
                }
            }
            sync_both(streams);
            watchdog.end();
            cb.download_work(out, streams);

            uint64_t d = count_bitdiffs(out[0], out[1], "l2pf_sym", true) +
                         count_bitdiffs(out[0], ref[0], "l2pf_dev0_vs_base", true) +
                         count_bitdiffs(out[1], ref[0], "l2pf_dev1_vs_base", true);

            if ((is_ls || (is_p2p && ggml_cuda_ar_pipeline_is_p2p(p_pf))) && c.count <= 100000) {
                // Verify CUDA graph capture + replay with L2PF active.
                cudaGraph_t graphs[2] = {};
                cudaGraphExec_t execs[2] = {};
                sync_both(streams);
                ggml_cuda_ar_lockstep_capture_begin(p_pf, c.n_ar);
                for (int dev = 0; dev < 2; ++dev) {
                    CUDA_CK(cudaSetDevice(dev));
                    CUDA_CK(cudaStreamBeginCapture(streams[dev], cudaStreamCaptureModeRelaxed));
                }
                for (int k = 0; k < c.n_ar; ++k) {
                    ggml_tensor * pair[2] = { cb.t[0][k], cb.t[1][k] };
                    if (!ggml_cuda_ar_allreduce_l2pf(p_pf, be, pair, c.next_mm)) {
                        std::fprintf(stderr, "FAIL: l2pf graph capture failed\n");
                        std::_Exit(1);
                    }
                }
                for (int dev = 0; dev < 2; ++dev) {
                    CUDA_CK(cudaSetDevice(dev));
                    CUDA_CK(cudaStreamEndCapture(streams[dev], &graphs[dev]));
                    CUDA_CK(cudaGraphInstantiate(&execs[dev], graphs[dev], nullptr, nullptr, 0));
                }
                ggml_cuda_ar_lockstep_capture_end(p_pf);

                cb.reset_work(streams); sync_both(streams);
                watchdog.begin("l2pf_graph", c.name, c.n_ar);
                launch_graph_pair(execs, streams);
                sync_both(streams);
                ggml_cuda_ar_lockstep_note_graph_replay(p_pf, c.n_ar);
                watchdog.end();
                cb.download_work(out, streams);
                d += count_bitdiffs(out[0], out[1], "l2pf_graph_sym", true) +
                     count_bitdiffs(out[0], ref[0], "l2pf_graph_vs_base", true);
                for (int dev = 0; dev < 2; ++dev) {
                    CUDA_CK(cudaSetDevice(dev));
                    CUDA_CK(cudaGraphExecDestroy(execs[dev]));
                    CUDA_CK(cudaGraphDestroy(graphs[dev]));
                }
            }

            std::printf("UNIT l2pf mode=%s p2p=%d %s bitdiff %llu\n",
                        is_p2p ? "p2p" : (is_ls ? "lockstep" : "stock"),
                        ggml_cuda_ar_pipeline_is_p2p(p_pf) ? 1 : 0,
                        c.name, (unsigned long long) d);
            total_diffs += d;
        }
        ggml_cuda_ar_pipeline_free(p_pf);
        ggml_cuda_ar_pipeline_free(p_base);
    }

    // Microbench: cold-L2 -> AR -> REAL MUL_MAT (k_ait_mmv for AIT3, k_ai5_verify_imma for AIT5_U)
    // via ggml_backend_graph_compute_async, interleaved ABBA with per-round spread.
    set_env_var("GGML_CUDA_AR_P2P", "0");
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
    set_env_var("GGML_CUDA_AR_L2PF", "0");
    ggml_cuda_ar_pipeline * p_s0 = ggml_cuda_ar_pipeline_init(devs, 2);
    set_env_var("GGML_CUDA_AR_L2PF", "1");
    ggml_cuda_ar_pipeline * p_s1 = ggml_cuda_ar_pipeline_init(devs, 2);

    const int n_iters = std::max(timing_iters, 20);
    const size_t flush_bytes = 24u * 1024u * 1024u; // 4x RTX 3090 6 MiB L2
    uint4 * d_flush[2] = {};
    cudaEvent_t ev_c0[2] = {}, ev_c1[2] = {};
    for (int d = 0; d < 2; ++d) {
        CUDA_CK(cudaSetDevice(d));
        CUDA_CK(cudaMalloc(&d_flush[d], flush_bytes));
        CUDA_CK(cudaEventCreate(&ev_c0[d]));
        CUDA_CK(cudaEventCreate(&ev_c1[d]));
    }

    struct BenchL2 { const char * name; L2PfWeightFixture * fix; };
    const BenchL2 benches[] = {
        { "AIT3_real_mmv_160KiB",  &fix_ait3 },
        { "AIT5U_real_imma_160KiB", &fix_ai5u },
    };
    for (const auto & b : benches) {
        ChainBuffers cb(be, 1, 40960, GGML_TYPE_F32);
        fill_typed_batch(cb, streams, 0x5a770001u ^ (uint32_t) (b.fix == &fix_ait3));
        std::vector<double> ar_samples[2], cons_samples[2], comb_samples[2];

        for (int it = 0; it < n_iters + 4; ++it) {
            for (int step = 0; step < 2; ++step) {
                const int arm = (it & 1) ? (1 - step) : step; // ABBA interleaved
                ggml_cuda_ar_pipeline * p = (arm == 0) ? p_s0 : p_s1;
                ggml_tensor ** next_mm    = (arm == 0) ? nullptr : b.fix->mm;

                // Flush L2 on both cards before measuring AR + real MUL_MAT.
                for (int d = 0; d < 2; ++d) {
                    CUDA_CK(cudaSetDevice(d));
                    k_l2_flush<<<256, 256, 0, streams[d]>>>(d_flush[d], flush_bytes >> 4, (uint32_t) (it * 7 + arm));
                }
                cb.reset_work(streams);
                sync_both(streams);

                const auto t0 = std::chrono::steady_clock::now();
                ggml_tensor * pair[2] = { cb.t[0][0], cb.t[1][0] };
                if (!ggml_cuda_ar_allreduce_l2pf(p, be, pair, next_mm)) {
                    std::fprintf(stderr, "FAIL: l2pf bench ar failed\n");
                    std::_Exit(1);
                }
                for (int d = 0; d < 2; ++d) {
                    CUDA_CK(cudaSetDevice(d));
                    CUDA_CK(cudaEventRecord(ev_c0[d], streams[d]));
                    if (ggml_backend_graph_compute_async(be[d], b.fix->cg[d]) != GGML_STATUS_SUCCESS) {
                        std::fprintf(stderr, "FAIL: l2pf real MUL_MAT compute failed on dev %d\n", d);
                        std::_Exit(1);
                    }
                    CUDA_CK(cudaEventRecord(ev_c1[d], streams[d]));
                }
                sync_both(streams);
                const auto t1 = std::chrono::steady_clock::now();

                float c0_ms = 0.0f, c1_ms = 0.0f;
                CUDA_CK(cudaEventElapsedTime(&c0_ms, ev_c0[0], ev_c1[0]));
                CUDA_CK(cudaEventElapsedTime(&c1_ms, ev_c0[1], ev_c1[1]));
                if (it >= 4) {
                    cons_samples[arm].push_back(0.5 * ((double) c0_ms + (double) c1_ms) * 1000.0);
                    comb_samples[arm].push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                }

                // Pure AR latency check (16 ARs back-to-back) on first 10 measured iters.
                if (it < 14) {
                    cb.reset_work(streams); sync_both(streams);
                    const auto a0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < 16; ++r) {
                        (void) ggml_cuda_ar_allreduce_l2pf(p, be, pair, next_mm);
                    }
                    sync_both(streams);
                    const auto a1 = std::chrono::steady_clock::now();
                    if (it >= 4) {
                        ar_samples[arm].push_back(std::chrono::duration<double, std::micro>(a1 - a0).count() / 16.0);
                    }
                }
            }
        }
        const double c_base = stats_median(cons_samples[0]);
        const double c_pf   = stats_median(cons_samples[1]);
        const double t_base = stats_median(comb_samples[0]);
        const double t_pf   = stats_median(comb_samples[1]);
        const double a_base = stats_median(ar_samples[0]);
        const double a_pf   = stats_median(ar_samples[1]);
        const double c0_min = *std::min_element(cons_samples[0].begin(), cons_samples[0].end());
        const double c0_max = *std::max_element(cons_samples[0].begin(), cons_samples[0].end());
        const double c1_min = *std::min_element(cons_samples[1].begin(), cons_samples[1].end());
        const double c1_max = *std::max_element(cons_samples[1].begin(), cons_samples[1].end());
        std::printf("ARBENCH L2PF %s ar_only_med %.2f->%.2f (%+.2f us) | "
                    "gemm_med %.2f [%.2f..%.2f] -> %.2f [%.2f..%.2f] (saved %+.2f us) | "
                    "comb_med %.2f -> %.2f (net %+.2f us) iters %d\n",
                    b.name, a_base, a_pf, a_pf - a_base,
                    c_base, c0_min, c0_max, c_pf, c1_min, c1_max, c_base - c_pf,
                    t_base, t_pf, t_base - t_pf, n_iters);
        std::fflush(stdout);
    }

    for (int d = 0; d < 2; ++d) {
        CUDA_CK(cudaSetDevice(d));
        CUDA_CK(cudaEventDestroy(ev_c0[d]));
        CUDA_CK(cudaEventDestroy(ev_c1[d]));
        CUDA_CK(cudaFree(d_flush[d]));
    }
    ggml_cuda_ar_pipeline_free(p_s1);
    ggml_cuda_ar_pipeline_free(p_s0);
    set_env_var("GGML_CUDA_AR_L2PF", nullptr);
    set_env_var("GGML_CUDA_AR_LOCKSTEP", nullptr);
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_Q8", nullptr);
    set_env_var("GGML_CUDA_AR_P2P", nullptr);
    return total_diffs;
}

// --p2p-graph: P2P AllReduce (GGML_CUDA_AR_P2P=2)
// vs the default host-staged path at real 27B -sm tensor sizes. Decode shapes (n_embd 5120 F32: 1 token = 20 KiB,
// 4-token MTP verify = 80 KiB; 128 ARs per chain = 64 layers x 2) run eager and inside CUDA graphs (whole chain
// captured per card); prefill shapes (ub 512 = 10 MiB, ub 2048 = 40 MiB) run eager only, as in the server.
// Arms interleaved per iteration. EVERY call is checked word by word: dev0 == dev1 bitwise, == the host-staged eager
// reference bitwise, and within BF16 tolerance of the CPU sum a+b. Any bad word prints BADWORD and exits 2 at once.
struct P2PGArm {
    const char * name;
    const char * p2p;       // GGML_CUDA_AR_P2P value
    const char * lockstep;  // GGML_CUDA_AR_LOCKSTEP value (nullptr = default)
    bool         graph;
    ggml_cuda_ar_pipeline * p = nullptr;
    cudaGraph_t     graphs[2] = {};
    cudaGraphExec_t execs[2]  = {};
    std::vector<double> us;
};

static uint64_t p2pg_check_words(const std::vector<uint8_t> out[2], const std::vector<uint8_t> & ref,
                                 const std::vector<float> & cpu_sum, const char * arm, const char * shape, int call) {
    const size_t n = cpu_sum.size();
    uint64_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t w0, w1, wr;
        std::memcpy(&w0, out[0].data() + 4 * i, 4);
        std::memcpy(&w1, out[1].data() + 4 * i, 4);
        std::memcpy(&wr, ref.data() + 4 * i, 4);
        float g; std::memcpy(&g, &w0, 4);
        const float e = cpu_sum[i];
        const bool tol_ok = std::isfinite(g) && std::fabs(g - e) <= 0.02f * std::fabs(e) + 0.03f;
        if (w0 != w1 || w0 != wr || !tol_ok) {
            if (bad < 4) {
                std::printf("BADWORD arm %s shape %s call %d idx %zu dev0 0x%08x dev1 0x%08x ref 0x%08x cpu %.6g\n",
                            arm, shape, call, i, w0, w1, wr, e);
            }
            ++bad;
        }
    }
    return bad;
}

// GGML_CUDA_AR_P2P=3 mixed sizes on ONE pipeline: 20 KiB / 80 KiB / 1.5 MiB / 10 MiB calls interleaved,
// fresh random inputs every call, each call word-checked against a host-staged pipeline and the CPU sum, and the path taken
// checked with the per-path call counters (P2P iff input >= 1 MiB). Returns 0 = PASS, 2 = bad word, 3 = wrong path / setup.
static int test_p2p_sized_mixed(ggml_backend_t be[2], cudaStream_t streams[2], HangWatchdog & watchdog) {
    const int devs[2] = { 0, 1 };
    const char * ar_vars[] = { "GGML_CUDA_AR_P2P", "GGML_CUDA_AR_Q8", "GGML_CUDA_AR_Q8_THRESHOLD", "GGML_CUDA_AR_LOCKSTEP",
                               "GGML_CUDA_TS_AR_POOL", "GGML_CUDA_AR_BF16_THRESHOLD", "GGML_CUDA_AR_COPY_THRESHOLD", "GGML_CUDA_AR_P2P_MIN_BYTES" };
    for (const char * v : ar_vars) { set_env_var(v, nullptr); }
    set_env_var("GGML_CUDA_AR_P2P", "0");
    ggml_cuda_ar_pipeline * p_ref = ggml_cuda_ar_pipeline_init(devs, 2);
    set_env_var("GGML_CUDA_AR_P2P", "3");
    ggml_cuda_ar_pipeline * p_sz = ggml_cuda_ar_pipeline_init(devs, 2);
    for (const char * v : ar_vars) { set_env_var(v, nullptr); }
    if (!p_ref || !p_sz || ggml_cuda_ar_pipeline_is_p2p(p_ref) || !ggml_cuda_ar_pipeline_is_p2p(p_sz)) {
        std::printf("FAIL: sized mixed setup (ref=%p sized=%p sized_is_p2p=%d)\n", (void *) p_ref, (void *) p_sz,
                    p_sz ? (int) ggml_cuda_ar_pipeline_is_p2p(p_sz) : -1);
        return 3;
    }
    const int counts[4] = { 5120, 20480, 393216, 2621440 };
    const char * names[4] = { "20KiB", "80KiB", "1.5MiB", "10MiB" };
    ChainBuffers * bufs[4];
    for (int k = 0; k < 4; ++k) { bufs[k] = new ChainBuffers(be, 1, counts[k], GGML_TYPE_F32); }
    uint64_t n_p2p = 0, n_host = 0, calls = 0;
    int rc = 0;
    std::mt19937 order_rng(0x5172EDu);
    int prev_k = -1;
    int seen_pair[4][4] = {};
    for (int it = 0; it < 160 && rc == 0; ++it) {
        const int k = (int) (order_rng() % 4u);  // random order: every size-to-size transition occurs (counted below)
        if (prev_k >= 0) { seen_pair[prev_k][k]++; }
        prev_k = k;
        ChainBuffers & cb = *bufs[k];
        std::mt19937 rng(0xB1E5u + (uint32_t) it);
        std::uniform_real_distribution<float> mag(0.25f, 2.0f);
        std::vector<float> cpu_sum((size_t) counts[k]);
        for (int i = 0; i < counts[k]; ++i) {
            const float a = ((rng() & 1u) ? 1.0f : -1.0f) * mag(rng);
            const float b = ((rng() & 1u) ? 1.0f : -1.0f) * mag(rng);
            cb.h_init_f32(0)[i] = a; cb.h_init_f32(1)[i] = b; cpu_sum[(size_t) i] = a + b;
        }
        cb.upload_init(streams);
        std::vector<uint8_t> ref[2], out[2];
        watchdog.begin("sized_mixed_ref", names[k], 1);
        cb.reset_work(streams); sync_both(streams);
        run_eager_chain(p_ref, be, cb, streams, -1, nullptr, nullptr); sync_both(streams);
        watchdog.end();
        cb.download_work_bytes(ref, streams);
        uint64_t c0p, c0h, c1p, c1h;
        ggml_cuda_ar_pipeline_path_counts(p_sz, &c0p, &c0h);
        watchdog.begin("sized_mixed", names[k], 1);
        cb.reset_work(streams); sync_both(streams);
        run_eager_chain(p_sz, be, cb, streams, -1, nullptr, nullptr); sync_both(streams);
        watchdog.end();
        ggml_cuda_ar_pipeline_path_counts(p_sz, &c1p, &c1h);
        cb.download_work_bytes(out, streams);
        ++calls;
        const bool want_p2p = (size_t) counts[k] * sizeof(float) >= 1024 * 1024;
        if (c1p - c0p != (want_p2p ? 1u : 0u) || c1h - c0h != (want_p2p ? 0u : 1u)) {
            std::printf("FAIL: sized mixed call %d size %s took the wrong path (p2p +%llu host +%llu, want %s)\n", it, names[k],
                        (unsigned long long) (c1p - c0p), (unsigned long long) (c1h - c0h), want_p2p ? "p2p" : "host");
            rc = 3; break;
        }
        n_p2p += c1p - c0p; n_host += c1h - c0h;
        if (p2pg_check_words(ref, ref[0], cpu_sum, "sized_mixed_ref", names[k], it) != 0) { rc = 2; break; }
        const uint64_t b = p2pg_check_words(out, ref[0], cpu_sum, "sized_mixed", names[k], it);
        if (b != 0) {
            std::printf("BADWORD STOP arm sized_mixed shape %s call %d bad_words %llu\n", names[k], it, (unsigned long long) b);
            rc = 2; break;
        }
    }
    int pairs_seen = 0;
    for (int a = 0; a < 4; ++a) { for (int b = 0; b < 4; ++b) { pairs_seen += seen_pair[a][b] > 0; } }
    if (rc == 0 && pairs_seen < 16) {
        std::printf("FAIL: sized mixed covered only %d of 16 size transitions\n", pairs_seen);
        rc = 3;
    }
    std::printf("P2PS_MIXED transitions %d/16 calls %llu p2p_path %llu host_path %llu bad_words %s -> %s\n", pairs_seen, (unsigned long long) calls,
                (unsigned long long) n_p2p, (unsigned long long) n_host, rc == 2 ? ">0" : "0", rc == 0 ? "PASS" : "FAIL");
    std::fflush(stdout);
    if (rc == 2) { return rc; }  // leave buffers; the caller exits at once
    for (int k = 0; k < 4; ++k) { delete bufs[k]; }
    ggml_cuda_ar_pipeline_free(p_sz);
    ggml_cuda_ar_pipeline_free(p_ref);
    return rc;
}

static int test_p2p_graph(ggml_backend_t be[2], cudaStream_t streams[2], HangWatchdog & watchdog, int dec_iters, int pf_iters) {
    const int devs[2] = { 0, 1 };
    const char * ar_vars[] = { "GGML_CUDA_AR_P2P", "GGML_CUDA_AR_Q8", "GGML_CUDA_AR_Q8_THRESHOLD", "GGML_CUDA_AR_LOCKSTEP",
                               "GGML_CUDA_TS_AR_POOL", "GGML_CUDA_AR_BF16_THRESHOLD", "GGML_CUDA_AR_COPY_THRESHOLD", "GGML_CUDA_AR_TAG3" };
    struct Shape { const char * name; int count; int n_ar; bool decode; };
    const Shape shapes[] = {
        { "dec1_20KiB",   5120,          128, true  },
        { "dec4_80KiB",   5120 * 4,      128, true  },
        { "mid256KiB",    65536,         32,  false },   // threshold region (reviews 025920Z item 3, 030505Z item 4)
        { "mid512KiB",    131072,        32,  false },
        { "mid1MiB",      262144,        16,  false },
        { "mid2MiB",      524288,        16,  false },
        { "mid4MiB",      1048576,       8,   false },
        { "pf512_10MiB",  5120 * 512,    8,   false },
        { "pf2048_40MiB", 5120 * 2048,   4,   false },
    };
    uint64_t total_calls = 0;
    for (const Shape & s : shapes) {
        std::vector<P2PGArm> arms;
        arms.push_back({ "host_eager", "0", nullptr, false });
        arms.push_back({ "p2p_eager",  "2", nullptr, false });
        arms.push_back({ "p2p_sized",  "3", nullptr, false });  // GGML_CUDA_AR_P2P=3: host-staged below 1 MiB, P2P at/above
        if (s.decode) {
            arms.push_back({ "host_graph_ls", "0", "1",     true });
            arms.push_back({ "p2p_graph",     "2", nullptr, true });
            arms.push_back({ "p2p_graph_ls",  "2", "1",     true });
        }
        for (P2PGArm & a : arms) {
            for (const char * v : ar_vars) { set_env_var(v, nullptr); }
            set_env_var("GGML_CUDA_AR_P2P", a.p2p);
            if (a.lockstep) { set_env_var("GGML_CUDA_AR_LOCKSTEP", a.lockstep); }
            a.p = ggml_cuda_ar_pipeline_init(devs, 2);
            if (!a.p) { std::printf("FAIL: pipeline init %s\n", a.name); return 3; }
            const bool want_p2p = std::strcmp(a.p2p, "0") != 0;
            if (ggml_cuda_ar_pipeline_is_p2p(a.p) != want_p2p) { std::printf("FAIL: %s is_p2p=%d\n", a.name, (int) ggml_cuda_ar_pipeline_is_p2p(a.p)); return 3; }
        }
        for (const char * v : ar_vars) { set_env_var(v, nullptr); }

        ChainBuffers cb(be, s.n_ar, s.count, GGML_TYPE_F32);
        const size_t total = (size_t) s.n_ar * (size_t) s.count;
        // Two input sets (own device init buffers, own CPU sums, own host-staged references); calls alternate between
        // them, so a stale read of the previous call's data can never match the expected words.
        uint8_t * d_set[2][2] = {};       // [set][dev]
        std::vector<float> cpu_sum[2];
        std::vector<uint8_t> ref[2][2];   // [set][dev]
        std::vector<uint8_t> out[2];
        for (int set = 0; set < 2; ++set) {
            std::mt19937 rng(0x5eed0000u ^ (uint32_t) s.count ^ (uint32_t) (set * 0x9e3779b9u));
            std::uniform_real_distribution<float> mag(0.25f, 2.0f);
            cpu_sum[set].resize(total);
            for (size_t i = 0; i < total; ++i) {
                const float a = ((rng() & 1u) ? 1.0f : -1.0f) * mag(rng);
                const float b = ((rng() & 1u) ? 1.0f : -1.0f) * mag(rng);
                cb.h_init_f32(0)[i] = a; cb.h_init_f32(1)[i] = b; cpu_sum[set][i] = a + b;
            }
            for (int d = 0; d < 2; ++d) {
                CUDA_CK(cudaSetDevice(d));
                CUDA_CK(cudaMalloc(&d_set[set][d], total * sizeof(float)));
                CUDA_CK(cudaMemcpy(d_set[set][d], cb.h_init[d].data(), total * sizeof(float), cudaMemcpyHostToDevice));
            }
        }
        auto use_set = [&](int set) { for (int d = 0; d < 2; ++d) { cb.d_init[d] = d_set[set][d]; } };
        uint8_t * own_init[2] = { cb.d_init[0], cb.d_init[1] };

        // References: host-staged eager (arm 0), one call per set.
        for (int set = 0; set < 2; ++set) {
            use_set(set);
            cb.reset_work(streams); sync_both(streams);
            run_eager_chain(arms[0].p, be, cb, streams, -1, nullptr, nullptr);
            sync_both(streams);
            cb.download_work_bytes(ref[set], streams);
            const uint64_t b = p2pg_check_words(ref[set], ref[set][0], cpu_sum[set], "host_eager_ref", s.name, -1 - set);
            if (b != 0) {
                std::printf("BADWORD reference itself bad (set %d, %llu)\n", set, (unsigned long long) b); return 2;
            }
        }
        if (std::memcmp(ref[0][0].data(), ref[1][0].data(), ref[0][0].size()) == 0) {
            std::printf("FAIL: the two input sets give identical references\n"); return 3;
        }

        for (P2PGArm & a : arms) {
            if (!a.graph) { continue; }
            cb.reset_work(streams);
            capture_graph_chain(a.p, be, cb, streams, -1, nullptr, nullptr, a.graphs, a.execs);
        }

        const int iters  = s.decode ? dec_iters : pf_iters;
        const int warmup = s.decode ? 10 : 2;
        for (int it = 0; it < warmup + iters; ++it) {
            for (size_t k = 0; k < arms.size(); ++k) {
                const size_t j = (k + (size_t) it) % arms.size();      // rotate arm order per iteration
                P2PGArm & a = arms[j];
                const int set = (int) (((size_t) it + j) & 1u);         // each arm alternates input sets call to call, every shape
                use_set(set);
                watchdog.begin(a.name, s.name, s.n_ar);
                cb.reset_work(streams);
                sync_both(streams);
                const auto t0 = std::chrono::steady_clock::now();
                if (a.graph) {
                    launch_graph_pair(a.execs, streams);
                } else {
                    run_eager_chain(a.p, be, cb, streams, -1, nullptr, nullptr);
                }
                sync_both(streams);
                const auto t1 = std::chrono::steady_clock::now();
                watchdog.end();
                if (a.graph) { ggml_cuda_ar_lockstep_note_graph_replay(a.p, s.n_ar); }
                cb.download_work_bytes(out, streams);
                const uint64_t b = p2pg_check_words(out, ref[set][0], cpu_sum[set], a.name, s.name, it);
                ++total_calls;
                if (b != 0) {
                    std::printf("BADWORD STOP arm %s shape %s call %d bad_words %llu\n", a.name, s.name, it, (unsigned long long) b);
                    std::fflush(stdout);
                    return 2;
                }
                if (it >= warmup) {
                    a.us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / s.n_ar);
                }
            }
        }
        double base_med = 0.0;
        for (P2PGArm & a : arms) {
            std::sort(a.us.begin(), a.us.end());
            const size_t m = a.us.size();
            const double med = a.us[m / 2], p10 = a.us[m / 10], p90 = a.us[(m * 9) / 10];
            if (&a == &arms[0]) { base_med = med; }
            std::printf("P2PG %s arm %s per_sync_us med %.2f p10 %.2f p90 %.2f calls %zu vs_host_eager %.3fx bad_words 0\n",
                        s.name, a.name, med, p10, p90, m, med > 0.0 ? base_med / med : 0.0);
            std::fflush(stdout);
        }
        for (P2PGArm & a : arms) {
            if (a.graph) {
                for (int d = 0; d < 2; ++d) {
                    CUDA_CK(cudaSetDevice(d));
                    CUDA_CK(cudaGraphExecDestroy(a.execs[d]));
                    CUDA_CK(cudaGraphDestroy(a.graphs[d]));
                }
            }
            ggml_cuda_ar_pipeline_free(a.p);
        }
        for (int d = 0; d < 2; ++d) {
            cb.d_init[d] = own_init[d];
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaFree(d_set[0][d]));
            CUDA_CK(cudaFree(d_set[1][d]));
        }
    }
    std::printf("P2PG DONE calls_checked %llu bad_words 0\n", (unsigned long long) total_calls);
    return 0;
}

int main(int argc, char ** argv) {
    int  replays      = 10000;
    int  timing_iters = 50;
    int  timeout_s    = 60;
    bool check_gate   = false;
    bool neg_control  = false;
    bool to_control   = false;
    bool tagged_only    = false;
    bool wire_q8_only   = false;
    bool p2p_only       = false;
    bool mapped_only    = false;
    bool l2pf_only      = false;
    bool fuse_tag3_only = false;
    bool fuse_sandwich_only = false;
    bool p2p_graph      = false;
    if (const char * e = std::getenv("GGML_TEST_AR_NEG_CONTROL"); e != nullptr && std::atoi(e) != 0) {
        neg_control = true;
    }

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--replays") == 0 && i + 1 < argc) {
            replays = std::max(80, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            timing_iters = std::max(5, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) {
            timeout_s = std::max(5, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--check-gate") == 0) {
            check_gate = true;
        } else if (std::strcmp(argv[i], "--neg-control") == 0) {
            neg_control = true;
        } else if (std::strcmp(argv[i], "--timeout-control") == 0) {
            to_control = true;
        } else if (std::strcmp(argv[i], "--tagged") == 0) {
            tagged_only = true;
        } else if (std::strcmp(argv[i], "--wire-q8") == 0) {
            wire_q8_only = true;
        } else if (std::strcmp(argv[i], "--p2p") == 0) {
            p2p_only = true;
        } else if (std::strcmp(argv[i], "--p2p-graph") == 0) {
            p2p_graph = true;
        } else if (std::strcmp(argv[i], "--mapped") == 0) {
            mapped_only = true;
        } else if (std::strcmp(argv[i], "--l2pf") == 0) {
            l2pf_only = true;
        } else if (std::strcmp(argv[i], "--fuse-tag3") == 0) {
            fuse_tag3_only = true;
        } else if (std::strcmp(argv[i], "--fuse-sandwich") == 0) {
            fuse_sandwich_only = true;
        } else {
            std::fprintf(stderr, "Usage: %s [--replays N] [--iters N] [--timeout SEC] [--check-gate] [--neg-control] [--timeout-control] [--tagged] [--wire-q8] [--p2p] [--mapped] [--l2pf] [--fuse-tag3] [--fuse-sandwich] [--p2p-graph]\n", argv[0]);
            return 1;
        }
    }

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) {
        std::fprintf(stderr, "SKIP: need >= 2 CUDA GPUs (found %d)\n", n_dev);
        return 77;
    }

    int can_p2p_01 = 0, can_p2p_10 = 0;
    CUDA_CK(cudaDeviceCanAccessPeer(&can_p2p_01, 0, 1));
    CUDA_CK(cudaDeviceCanAccessPeer(&can_p2p_10, 1, 0));

    int clock_khz[2] = { 0, 0 };
    uint64_t cycles_per_us[2] = { 1500, 1500 };
    for (int d = 0; d < 2; ++d) {
        if (cudaDeviceGetAttribute(&clock_khz[d], cudaDevAttrClockRate, d) != cudaSuccess || clock_khz[d] <= 0) {
            clock_khz[d] = 1500000;
        }
        cycles_per_us[d] = (uint64_t) std::max(1, clock_khz[d] / 1000);
    }

    std::printf("INFO devices=%d p2p=%d/%d gpu0_clock_khz=%d gpu1_clock_khz=%d replays=%d iters=%d\n",
                n_dev, can_p2p_01, can_p2p_10, clock_khz[0], clock_khz[1], replays, timing_iters);
    std::fflush(stdout);

    ggml_backend_t be[2] = { ggml_backend_cuda_init(0), ggml_backend_cuda_init(1) };
    if (!be[0] || !be[1]) {
        std::fprintf(stderr, "FAIL: ggml_backend_cuda_init failed\n");
        return 1;
    }

    cudaStream_t streams[2] = {
        ggml_cuda_ar_backend_stream(be[0]),
        ggml_cuda_ar_backend_stream(be[1]),
    };

    const int devs[2] = { 0, 1 };

    // Arm A pipeline: legacy baseline (GGML_CUDA_AR_LOCKSTEP=0, GGML_CUDA_TS_AR_POOL=0), FP32 wire, chunked < 1 MiB.
    set_env_var("GGML_CUDA_AR_P2P", "0");
    set_env_var("GGML_CUDA_AR_Q8", "0");
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
    set_env_var("GGML_CUDA_TS_AR_POOL", "0");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "0");
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
    ggml_cuda_ar_pipeline * p_stock = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_stock || ggml_cuda_ar_pipeline_is_lockstep(p_stock)) {
        std::fprintf(stderr, "FAIL: stock pipeline init failed or unexpectedly lockstep\n");
        return 1;
    }

    // [TSP35-POOL8] the legacy arm above (GGML_CUDA_TS_AR_POOL=0) must be the 2-slot host-sync ring
    if (ggml_cuda_ar_pipeline_pool_size(p_stock) != -2) {
        std::fprintf(stderr, "FAIL: GGML_CUDA_TS_AR_POOL=0 pool size %d, want -2 (2-slot host-sync ring)\n", ggml_cuda_ar_pipeline_pool_size(p_stock));
        return 1;
    }
    // Verify the shipped default AllReduce config: the Q8 wire is opt-in (flag-off since 9d9b25ebf), so with the
    // variables unset the pipeline must NOT use the lossy Q8 wire; with GGML_CUDA_TS_AR_POOL unset the ring is the legacy
    // 2-slot one (opt-in: set it to 8 to use the pool, TSP35).
    set_env_var("GGML_CUDA_AR_Q8", nullptr);
    set_env_var("GGML_CUDA_TS_AR_POOL", nullptr);
    set_env_var("GGML_CUDA_AR_Q8_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_FUSE_NORM", nullptr);
    set_env_var("GGML_CUDA_AR_TAG3", nullptr);
    ggml_cuda_ar_pipeline * p_def = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_def || ggml_cuda_ar_pipeline_is_q8(p_def) ||
            ggml_cuda_ar_pipeline_is_fuse_norm(p_def) ||
            ggml_cuda_ar_pipeline_is_tag3(p_def)) {
        std::fprintf(stderr, "FAIL: default pipeline init failed or opt-in AR feature active by default\n");
        return 1;
    }
    if (ggml_cuda_ar_pipeline_pool_size(p_def) != -2) {
        std::fprintf(stderr, "FAIL: default pool size %d, want -2 (variable unset = 2-slot ring)\n", ggml_cuda_ar_pipeline_pool_size(p_def));
        return 1;
    }
    ggml_cuda_ar_pipeline_free(p_def);
    set_env_var("GGML_CUDA_TS_AR_POOL", "8");
    ggml_cuda_ar_pipeline * p_8 = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_8 || ggml_cuda_ar_pipeline_pool_size(p_8) != 8) {
        std::fprintf(stderr, "FAIL: GGML_CUDA_TS_AR_POOL=8 pool size %d, want 8\n", p_8 ? ggml_cuda_ar_pipeline_pool_size(p_8) : 0);
        return 1;
    }
    ggml_cuda_ar_pipeline_free(p_8);
    set_env_var("GGML_CUDA_TS_AR_POOL", "off");
    ggml_cuda_ar_pipeline * p_off = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_off || ggml_cuda_ar_pipeline_pool_size(p_off) != -2) {
        std::fprintf(stderr, "FAIL: GGML_CUDA_TS_AR_POOL=off pool size %d, want -2\n", p_off ? ggml_cuda_ar_pipeline_pool_size(p_off) : 0);
        return 1;
    }
    ggml_cuda_ar_pipeline_free(p_off);
    set_env_var("GGML_CUDA_TS_AR_POOL", nullptr);

    // Arm B / C pipeline: lockstep (GGML_CUDA_AR_LOCKSTEP=1, GGML_CUDA_TS_AR_POOL=0), FP32 wire, chunked < 1 MiB.
    set_env_var("GGML_CUDA_AR_Q8", "0");
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "1");
    set_env_var("GGML_CUDA_TS_AR_POOL", "0");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "0");
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
    ggml_cuda_ar_pipeline * p_ls = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_ls || !ggml_cuda_ar_pipeline_is_lockstep(p_ls)) {
        std::fprintf(stderr, "FAIL: lockstep pipeline init failed\n");
        return 1;
    }

    uint64_t * d_skew_sink[2] = { nullptr, nullptr };
    for (int d = 0; d < 2; ++d) {
        CUDA_CK(cudaSetDevice(d));
        CUDA_CK(cudaMalloc(&d_skew_sink[d], sizeof(uint64_t)));
    }

    HangWatchdog watchdog(timeout_s);
    uint64_t total_bitdiff = 0;

    if (p2p_graph) {
        int rc = test_p2p_sized_mixed(be, streams, watchdog);
        if (rc == 0) {
            rc = test_p2p_graph(be, streams, watchdog, 300, 20);
        }
        std::printf("P2P_GRAPH %s\n", rc == 0 ? "PASS" : "FAIL");
        std::fflush(stdout);
        if (rc != 0) {
            std::_Exit(rc);  // stop at once on a bad word; do not touch the pipelines again
        }
        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaFree(d_skew_sink[d]));
        }
        ggml_cuda_ar_pipeline_free(p_ls);
        ggml_cuda_ar_pipeline_free(p_stock);
        ggml_backend_free(be[0]);
        ggml_backend_free(be[1]);
        return 0;
    }

    if (wire_q8_only) {
        const uint64_t q8d = test_wire_q8(be, streams, watchdog, timing_iters, cycles_per_us, d_skew_sink);
        std::printf("WIRE_Q8 %s (bitdiff %llu)\n", q8d == 0 ? "PASS" : "FAIL", (unsigned long long) q8d);
        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaFree(d_skew_sink[d]));
        }
        ggml_cuda_ar_pipeline_free(p_ls);
        ggml_cuda_ar_pipeline_free(p_stock);
        ggml_backend_free(be[0]);
        ggml_backend_free(be[1]);
        return q8d != 0 ? 1 : 0;
    }

    if (mapped_only) {
        const uint64_t md = test_mapped_ingraph(be, streams, watchdog, timing_iters, cycles_per_us, d_skew_sink);
        std::printf("MAPPED_TEST %s (bitdiff %llu)\n", md == 0 ? "PASS" : "FAIL", (unsigned long long) md);
        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaFree(d_skew_sink[d]));
        }
        ggml_cuda_ar_pipeline_free(p_ls);
        ggml_cuda_ar_pipeline_free(p_stock);
        ggml_backend_free(be[0]);
        ggml_backend_free(be[1]);
        return md != 0 ? 1 : 0;
    }

    if (fuse_sandwich_only) {
        const bool hw_p2p = (can_p2p_01 != 0 && can_p2p_10 != 0);
        const uint64_t fsd = test_fuse_sandwich(be, streams, watchdog, hw_p2p);
        std::printf("FUSE_SANDWICH_TEST %s (bitdiff %llu)\n", fsd == 0 ? "PASS" : "FAIL", (unsigned long long) fsd);
        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaFree(d_skew_sink[d]));
        }
        ggml_cuda_ar_pipeline_free(p_ls);
        ggml_cuda_ar_pipeline_free(p_stock);
        ggml_backend_free(be[0]);
        ggml_backend_free(be[1]);
        return fsd != 0 ? 1 : 0;
    }

    if (fuse_tag3_only) {
        const bool hw_p2p = (can_p2p_01 != 0 && can_p2p_10 != 0);
        uint64_t ftd = 0;
        ftd += test_tag3_ar(be, streams, watchdog, timing_iters, cycles_per_us, d_skew_sink, hw_p2p);
        ftd += test_fuse_norm_and_tag3(be, streams, watchdog, cycles_per_us, d_skew_sink, hw_p2p);
        ftd += test_meta_fuse_tag3(be, watchdog, hw_p2p);
        std::printf("FUSE_TAG3_TEST %s (bitdiff %llu)\n", ftd == 0 ? "PASS" : "FAIL", (unsigned long long) ftd);
        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaFree(d_skew_sink[d]));
        }
        ggml_cuda_ar_pipeline_free(p_ls);
        ggml_cuda_ar_pipeline_free(p_stock);
        ggml_backend_free(be[0]);
        ggml_backend_free(be[1]);
        return ftd != 0 ? 1 : 0;
    }

    if (p2p_only) {
        const uint64_t p2pd = test_p2p(
            be, streams, watchdog, timing_iters, cycles_per_us, d_skew_sink,
            can_p2p_01 != 0 && can_p2p_10 != 0, /*require_p2p=*/ true);
        std::printf("P2P_TEST %s (bitdiff %llu)\n", p2pd == 0 ? "PASS" : "FAIL", (unsigned long long) p2pd);
        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaFree(d_skew_sink[d]));
        }
        ggml_cuda_ar_pipeline_free(p_ls);
        ggml_cuda_ar_pipeline_free(p_stock);
        ggml_backend_free(be[0]);
        ggml_backend_free(be[1]);
        return p2pd != 0 ? 1 : 0;
    }

    if (l2pf_only) {
        const uint64_t l2d = test_l2pf(be, streams, watchdog, timing_iters, cycles_per_us, d_skew_sink);
        std::printf("L2PF_TEST %s (bitdiff %llu)\n", l2d == 0 ? "PASS" : "FAIL", (unsigned long long) l2d);
        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaFree(d_skew_sink[d]));
        }
        ggml_cuda_ar_pipeline_free(p_ls);
        ggml_cuda_ar_pipeline_free(p_stock);
        ggml_backend_free(be[0]);
        ggml_backend_free(be[1]);
        return l2d != 0 ? 1 : 0;
    }

    if (tagged_only) {
        // T5 mode: tagged words bit-exact vs stock BF16 wire + per-AR microbench.
        const uint64_t tg = test_tagged(be, streams, watchdog, timing_iters, cycles_per_us, d_skew_sink);
        std::printf("TAGGED %s (bitdiff %llu)\n", tg == 0 ? "PASS" : "FAIL", (unsigned long long) tg);
        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaFree(d_skew_sink[d]));
        }
        ggml_cuda_ar_pipeline_free(p_ls);
        ggml_cuda_ar_pipeline_free(p_stock);
        ggml_backend_free(be[0]);
        ggml_backend_free(be[1]);
        return tg != 0 ? 1 : 0;
    }

    if (to_control) {
        // T4 mode: bounded peer wait positive arm + never-arriving-peer negative control.
        const uint64_t to_fails = test_timeout_control(be, streams, cycles_per_us, d_skew_sink, watchdog);
        std::printf("TIMEOUT_CONTROL %s (fails %llu)\n", to_fails == 0 ? "PASS" : "FAIL", (unsigned long long) to_fails);
        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaFree(d_skew_sink[d]));
        }
        ggml_cuda_ar_pipeline_free(p_ls);
        ggml_cuda_ar_pipeline_free(p_stock);
        ggml_backend_free(be[0]);
        ggml_backend_free(be[1]);
        return to_fails != 0 ? 1 : 0;
    }

    if (neg_control) {
        // Negative-control mode: intentionally omits the cross-stream fence in the
        // 4 x 2.5 MiB chained wrap test; MUST exit non-zero (bitdiff > 0).
        const uint64_t nc_diffs = test_stock_multichunk_wrap(be, streams, watchdog, true, cycles_per_us, d_skew_sink);
        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaFree(d_skew_sink[d]));
        }
        ggml_cuda_ar_pipeline_free(p_ls);
        ggml_cuda_ar_pipeline_free(p_stock);
        set_env_var("GGML_CUDA_AR_LOCKSTEP", nullptr);
        set_env_var("GGML_CUDA_TS_AR_POOL", nullptr);
        set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", nullptr);
        set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", nullptr);
        ggml_backend_free(be[0]);
        ggml_backend_free(be[1]);
        return nc_diffs != 0 ? 1 : 0;
    }

    // Primary benchmark shapes: 120 x 20 KiB (5120 floats) and 112 x 80 KiB (20480 floats).
    const SuiteSummary s_20k = run_suite(
        "20KiB", 5120, 120, replays, timing_iters, -1,
        cycles_per_us, d_skew_sink, p_stock, p_ls, be, streams, watchdog, 20261128u);
    total_bitdiff += s_20k.total_bitdiff;

    const SuiteSummary s_80k = run_suite(
        "80KiB", 20480, 112, replays, timing_iters, -1,
        cycles_per_us, d_skew_sink, p_stock, p_ls, be, streams, watchdog, 20261129u);
    total_bitdiff += s_80k.total_bitdiff;

    // Odd AR counts: n = 3 and n = 113 (exercises slot 2 wraparound).
    const int odd_replays = std::min(replays, 1600);
    const SuiteSummary s_odd3 = run_suite(
        "20KiB", 5120, 3, odd_replays, timing_iters, -1,
        cycles_per_us, d_skew_sink, p_stock, p_ls, be, streams, watchdog, 20261130u);
    total_bitdiff += s_odd3.total_bitdiff;

    const SuiteSummary s_odd113 = run_suite(
        "20KiB", 5120, 113, odd_replays, timing_iters, -1,
        cycles_per_us, d_skew_sink, p_stock, p_ls, be, streams, watchdog, 20261131u);
    total_bitdiff += s_odd113.total_bitdiff;

    // Injected ~500 us random skew on both GPU0 and GPU1 every 7th AR (20 replays each).
    const SuiteSummary s_skew0_120 = run_suite(
        "20KiB", 5120, 120, 20, 5, 0,
        cycles_per_us, d_skew_sink, p_stock, p_ls, be, streams, watchdog, 20261132u);
    total_bitdiff += s_skew0_120.total_bitdiff;

    const SuiteSummary s_skew1_120 = run_suite(
        "20KiB", 5120, 120, 20, 5, 1,
        cycles_per_us, d_skew_sink, p_stock, p_ls, be, streams, watchdog, 20261133u);
    total_bitdiff += s_skew1_120.total_bitdiff;

    const SuiteSummary s_skew0_113 = run_suite(
        "20KiB", 5120, 113, 20, 5, 0,
        cycles_per_us, d_skew_sink, p_stock, p_ls, be, streams, watchdog, 20261134u);
    total_bitdiff += s_skew0_113.total_bitdiff;

    const SuiteSummary s_skew1_113 = run_suite(
        "20KiB", 5120, 113, 20, 5, 1,
        cycles_per_us, d_skew_sink, p_stock, p_ls, be, streams, watchdog, 20261135u);
    total_bitdiff += s_skew1_113.total_bitdiff;

    // Q4: zero-sync eager <-> graph mixing on even and odd graphs.
    total_bitdiff += test_eager_graph_mix(p_stock, p_ls, be, streams, watchdog);

    // Q4: F32->BF16 wire (default BF16_THRESHOLD=1), F16, and BF16 coverage.
    total_bitdiff += test_wire_types(be, streams, watchdog);

    // Stock multi-chunk wraparound regression check (TSPMAX-B3 / Bug a).
    total_bitdiff += test_stock_multichunk_wrap(be, streams, watchdog);

    // T5: tagged words (GGML_CUDA_AR_TAGGED=1) bit-exact vs stock BF16 wire.
    total_bitdiff += test_tagged(be, streams, watchdog, timing_iters, cycles_per_us, d_skew_sink);

    // L1: larger AR slot pool + event-driven cudaStreamWaitEvent (wrap + skew + cap + mix + L01).
    total_bitdiff += test_large_pool(p_stock, be, streams, timing_iters, cycles_per_us, d_skew_sink, watchdog);

    // Block-32 Q8_0 SoA compressed PCIe wire gate + microbench.
    total_bitdiff += test_wire_q8(be, streams, watchdog, timing_iters, cycles_per_us, d_skew_sink);

    // TSPLIT-P2P-1STAGE gate + microbench (verifies non-P2P fallback or full P2P when supported).
    const bool hw_p2p = (can_p2p_01 != 0 && can_p2p_10 != 0);
    total_bitdiff += test_p2p(
        be, streams, watchdog, timing_iters, cycles_per_us, d_skew_sink,
        hw_p2p, /*require_p2p=*/ false);

    // Compact 1.33x tagged one-way push (GGML_CUDA_AR_TAG3=1) + standalone fused BF16
    // AR+ADD+RMSNorm*gamma (GGML_CUDA_AR_FUSE_NORM=1) across host & P2P + Meta end-to-end.
    total_bitdiff += test_tag3_ar(be, streams, watchdog, timing_iters, cycles_per_us, d_skew_sink, hw_p2p);
    total_bitdiff += test_fuse_norm_and_tag3(be, streams, watchdog, cycles_per_us, d_skew_sink, hw_p2p);
    total_bitdiff += test_meta_fuse_tag3(be, watchdog, hw_p2p);
    total_bitdiff += test_fuse_sandwich(be, streams, watchdog, hw_p2p);

    // Whole-step in-graph zero-copy mapped-host AllReduce (GGML_CUDA_AR_MAPPED=1).
    total_bitdiff += test_mapped_ingraph(be, streams, watchdog, timing_iters, cycles_per_us, d_skew_sink);

    const double speedup_20k = s_20k.c_us > 0.0 ? (s_20k.a_us / s_20k.c_us) : 0.0;
    const double speedup_80k = s_80k.c_us > 0.0 ? (s_80k.a_us / s_80k.c_us) : 0.0;
    const bool gate_abs_ok   = s_20k.c_us < 1800.0;
    const bool gate_spd_ok   = speedup_20k >= 2.5;
    std::printf("KILLGATE 20KiB_n120 C_us %.2f (<1800 %s) C_vs_A %.2fx (>=2.50x %s) | 80KiB_n112 C_vs_A %.2fx | total_bitdiff %llu\n",
                s_20k.c_us, gate_abs_ok ? "PASS" : "FAIL",
                speedup_20k, gate_spd_ok ? "PASS" : "FAIL",
                speedup_80k,
                (unsigned long long) total_bitdiff);
    std::fflush(stdout);

    for (int d = 0; d < 2; ++d) {
        CUDA_CK(cudaSetDevice(d));
        CUDA_CK(cudaFree(d_skew_sink[d]));
    }
    ggml_cuda_ar_pipeline_free(p_ls);
    ggml_cuda_ar_pipeline_free(p_stock);
    set_env_var("GGML_CUDA_AR_LOCKSTEP", nullptr);
    set_env_var("GGML_CUDA_TS_AR_POOL", nullptr);
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", nullptr);
    ggml_backend_free(be[0]);
    ggml_backend_free(be[1]);

    if (total_bitdiff != 0) {
        return 1;
    }
    if (check_gate && !(gate_abs_ok && gate_spd_ok)) {
        return 3;
    }
    return 0;
}
