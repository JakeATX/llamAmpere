// 2-GPU AllReduce microbench and correctness gate for GGML_CUDA_AR_LOCKSTEP.
// Exercises mapped pinned host memory (no P2P required) across three arms:
//   A: stock ggml_cuda_ar_allreduce (8 blocks, 2-slot pool + host cudaEventSynchronize)
//   B: lockstep non-blocking lean kernel (3-slot ring, device counter, eager)
//   C: Arm B captured into one whole-chain CUDA graph per card (2 cudaGraphLaunch)
//
// Tests 120 x 20 KiB and 112 x 80 KiB FP32, odd AR counts (3, 113), bit-exactness
// vs Arm A across many un-synced back-to-back replays, injected ~500 us random skew
// on GPU1 every 7th AR, and stock multi-chunk wraparound regression.
// Exits 77 when fewer than 2 CUDA GPUs are present; exits non-zero on any bitdiff or hang.

#include "allreduce.cuh"
#include "ggml.h"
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

// Busy-wait kernel on GPU1 to inject controlled inter-GPU arrival skew inside both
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
    ggml_context        * ctx[2] = {};
    ggml_backend_buffer_t buf[2] = {};
    std::vector<ggml_tensor *> t[2];
    float               * d_init[2] = {};
    std::vector<float>    h_init[2];

    ChainBuffers(ggml_backend_t be[2], int n_ar_, int count_) : n_ar(n_ar_), count(count_) {
        const size_t total_elems = (size_t) n_ar * (size_t) count;
        const size_t total_bytes = total_elems * sizeof(float);
        for (int d = 0; d < 2; ++d) {
            h_init[d].resize(total_elems);
            t[d].resize(n_ar, nullptr);
            ggml_init_params ip = { (size_t) (n_ar + 8) * ggml_tensor_overhead(), nullptr, true };
            ctx[d] = ggml_init(ip);
            if (!ctx[d]) {
                std::fprintf(stderr, "ggml_init failed on dev %d\n", d);
                std::_Exit(1);
            }
            for (int k = 0; k < n_ar; ++k) {
                t[d][k] = ggml_new_tensor_1d(ctx[d], GGML_TYPE_F32, count);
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

    void upload_init() {
        const size_t total_bytes = (size_t) n_ar * (size_t) count * sizeof(float);
        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            CUDA_CK(cudaMemcpy(d_init[d], h_init[d].data(), total_bytes, cudaMemcpyHostToDevice));
        }
    }

    void reset_work(cudaStream_t streams[2]) {
        const size_t elem_bytes = (size_t) count * sizeof(float);
        for (int d = 0; d < 2; ++d) {
            CUDA_CK(cudaSetDevice(d));
            for (int k = 0; k < n_ar; ++k) {
                CUDA_CK(cudaMemcpyAsync(
                    t[d][k]->data,
                    d_init[d] + (size_t) k * (size_t) count,
                    elem_bytes,
                    cudaMemcpyDeviceToDevice,
                    streams[d]));
            }
        }
    }

    void download_work(std::vector<float> out[2]) {
        const size_t total_elems = (size_t) n_ar * (size_t) count;
        const size_t elem_bytes  = (size_t) count * sizeof(float);
        for (int d = 0; d < 2; ++d) {
            out[d].resize(total_elems);
            CUDA_CK(cudaSetDevice(d));
            for (int k = 0; k < n_ar; ++k) {
                CUDA_CK(cudaMemcpy(
                    out[d].data() + (size_t) k * (size_t) count,
                    t[d][k]->data,
                    elem_bytes,
                    cudaMemcpyDeviceToHost));
            }
        }
    }
};

static void fill_full_range(ChainBuffers & cb, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    const size_t total = (size_t) cb.n_ar * (size_t) cb.count;
    for (size_t i = 0; i < total; ++i) {
        if (i % 31 == 0) {
            cb.h_init[0][i] = 16777216.0f;
            cb.h_init[1][i] = 0.75f;
        } else if (i % 31 == 1) {
            cb.h_init[0][i] = -0.0f;
            cb.h_init[1][i] = -0.0f;
        } else if (i % 31 == 2) {
            cb.h_init[0][i] = 1.0e-38f;
            cb.h_init[1][i] = 3.0e-39f;
        } else {
            cb.h_init[0][i] = dist(rng);
            cb.h_init[1][i] = dist(rng);
        }
    }
    cb.upload_init();
}

// Same-sign normal FP32 values scaled by 2^-80 so 80 consecutive in-place AR
// doublings stay strictly normal (no cancellation, no FTZ, no overflow) and
// match ldexpf(step0, 79) bit-for-bit.
static void fill_stress_batch(ChainBuffers & cb, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> mag(0.5f, 1.25f);
    const size_t total = (size_t) cb.n_ar * (size_t) cb.count;
    for (size_t i = 0; i < total; ++i) {
        const float sgn = (rng() & 1u) ? 1.0f : -1.0f;
        cb.h_init[0][i] = std::ldexp(sgn * mag(rng), -80);
        cb.h_init[1][i] = std::ldexp(sgn * mag(rng), -80);
    }
    cb.upload_init();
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

static void sync_both(cudaStream_t streams[2]) {
    CUDA_CK(cudaSetDevice(0));
    CUDA_CK(cudaStreamSynchronize(streams[0]));
    CUDA_CK(cudaSetDevice(1));
    CUDA_CK(cudaStreamSynchronize(streams[1]));
}

static void run_eager_chain(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t          be[2],
        ChainBuffers          & cb,
        cudaStream_t            streams[2],
        const std::vector<uint64_t> * skew_cycles,
        uint64_t              * d_skew_sink) {
    for (int k = 0; k < cb.n_ar; ++k) {
        if (skew_cycles != nullptr && (*skew_cycles)[k] > 0) {
            CUDA_CK(cudaSetDevice(1));
            k_skew_delay<<<1, 1, 0, streams[1]>>>((*skew_cycles)[k], d_skew_sink);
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
        const std::vector<uint64_t> * skew_cycles,
        uint64_t              * d_skew_sink,
        cudaGraph_t             graphs[2],
        cudaGraphExec_t         execs[2]) {
    sync_both(streams);
    ggml_cuda_ar_lockstep_capture_begin(p_ls, cb.n_ar);
    for (int d = 0; d < 2; ++d) {
        CUDA_CK(cudaSetDevice(d));
        CUDA_CK(cudaStreamBeginCapture(streams[d], cudaStreamCaptureModeRelaxed));
    }

    run_eager_chain(p_ls, be, cb, streams, skew_cycles, d_skew_sink);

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
        bool                    inject_skew,
        uint64_t                cycles_per_us,
        uint64_t              * d_skew_sink,
        ggml_cuda_ar_pipeline * p_stock,
        ggml_cuda_ar_pipeline * p_ls,
        ggml_backend_t          be[2],
        cudaStream_t            streams[2],
        HangWatchdog          & watchdog,
        uint32_t                base_seed) {
    SuiteSummary sum{};
    ChainBuffers cb(be, n_ar, count);

    std::vector<uint64_t> skew_cycles(n_ar, 0);
    if (inject_skew) {
        std::mt19937 srng(base_seed ^ 0x51e7u);
        std::uniform_int_distribution<int> us_dist(350, 650);
        for (int k = 0; k < n_ar; ++k) {
            if (k % 7 == 0) {
                skew_cycles[k] = (uint64_t) us_dist(srng) * cycles_per_us;
            }
        }
    }
    const std::vector<uint64_t> * skew_ptr = inject_skew ? &skew_cycles : nullptr;

    // Capture Arm C graph once for this (payload, n_ar, skew).
    cudaGraph_t     graphs[2] = {};
    cudaGraphExec_t execs[2]  = {};
    capture_graph_chain(p_ls, be, cb, streams, skew_ptr, d_skew_sink, graphs, execs);

    uint64_t diff_a = 0, diff_b = 0, diff_c = 0;

    // 1) Full-range 1-replay bit-exactness check vs Arm A (both cards).
    {
        fill_full_range(cb, base_seed + 1u);
        std::vector<float> ref_a[2], out_b[2], out_c[2];

        watchdog.begin("A", payload_label, n_ar);
        cb.reset_work(streams);
        sync_both(streams);
        run_eager_chain(p_stock, be, cb, streams, nullptr, nullptr);
        sync_both(streams);
        watchdog.end();
        cb.download_work(ref_a);
        diff_a += count_bitdiffs(ref_a[0], ref_a[1], "A_card0_vs_card1", true);

        watchdog.begin(inject_skew ? "B_skew" : "B", payload_label, n_ar);
        cb.reset_work(streams);
        sync_both(streams);
        run_eager_chain(p_ls, be, cb, streams, skew_ptr, d_skew_sink);
        sync_both(streams);
        watchdog.end();
        cb.download_work(out_b);
        diff_b += count_bitdiffs(out_b[0], ref_a[0], "B_dev0_vs_A", true);
        diff_b += count_bitdiffs(out_b[1], ref_a[0], "B_dev1_vs_A", true);

        watchdog.begin(inject_skew ? "C_skew" : "C", payload_label, n_ar);
        cb.reset_work(streams);
        sync_both(streams);
        launch_graph_pair(execs, streams);
        sync_both(streams);
        ggml_cuda_ar_lockstep_note_graph_replay(p_ls, n_ar);
        watchdog.end();
        cb.download_work(out_c);
        diff_c += count_bitdiffs(out_c[0], ref_a[0], "C_dev0_vs_A", true);
        diff_c += count_bitdiffs(out_c[1], ref_a[0], "C_dev1_vs_A", true);
    }

    // 2) Multi-replay zero-gap wraparound stress check (bit-exact vs Arm A).
    {
        const int batch_reps = inject_skew ? 5 : 80;
        const int total_reps = inject_skew ? 5 : std::max(batch_reps, replays);
        const int n_batches  = (total_reps + batch_reps - 1) / batch_reps;

        std::vector<float> ref_a[2], expected, out_chk[2];
        for (int b = 0; b < n_batches; ++b) {
            const int reps_this = std::min(batch_reps, total_reps - b * batch_reps);
            fill_stress_batch(cb, base_seed + 1000u + (uint32_t) b);

            watchdog.begin("A", payload_label, n_ar);
            cb.reset_work(streams);
            sync_both(streams);
            run_eager_chain(p_stock, be, cb, streams, nullptr, nullptr);
            sync_both(streams);
            watchdog.end();
            cb.download_work(ref_a);
            diff_a += count_bitdiffs(ref_a[0], ref_a[1], "A_stress_sym", b == 0);

            expected.resize(ref_a[0].size());
            for (size_t i = 0; i < ref_a[0].size(); ++i) {
                expected[i] = std::ldexp(ref_a[0][i], reps_this - 1);
            }

            // Stress Arm B eager on the first two batches (no host sync between chains).
            if (b < 2) {
                watchdog.begin(inject_skew ? "B_skew" : "B", payload_label, n_ar);
                cb.reset_work(streams);
                sync_both(streams);
                for (int r = 0; r < reps_this; ++r) {
                    run_eager_chain(p_ls, be, cb, streams, skew_ptr, d_skew_sink);
                }
                sync_both(streams);
                watchdog.end();
                cb.download_work(out_chk);
                diff_b += count_bitdiffs(out_chk[0], expected, "B_stress_dev0", b == 0);
                diff_b += count_bitdiffs(out_chk[1], expected, "B_stress_dev1", b == 0);
            }

            // Stress Arm C captured graph across all batches with zero host sync between replays.
            watchdog.begin(inject_skew ? "C_skew" : "C", payload_label, n_ar);
            cb.reset_work(streams);
            sync_both(streams);
            for (int r = 0; r < reps_this; ++r) {
                launch_graph_pair(execs, streams);
            }
            sync_both(streams);
            ggml_cuda_ar_lockstep_note_graph_replay(p_ls, n_ar);
            watchdog.end();
            cb.download_work(out_chk);
            diff_c += count_bitdiffs(out_chk[0], expected, "C_stress_dev0", b == 0);
            diff_c += count_bitdiffs(out_chk[1], expected, "C_stress_dev1", b == 0);
        }
    }

    // 3) Timing (median wall-clock microseconds per full n_ar chain).
    auto time_arm = [&](const char * arm_name, auto && fn, int warmup, int iters) -> double {
        fill_stress_batch(cb, base_seed + 9999u);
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
            run_eager_chain(p_stock, be, cb, streams, nullptr, nullptr);
        }, warmup, iters);
        std::printf("ARBENCH A %s n %d total_us %.2f per_ar_us %.2f bitdiff %llu hangs 0\n",
                    payload_label, n_ar, sum.a_us, sum.a_us / (double) n_ar,
                    (unsigned long long) diff_a);
        std::fflush(stdout);
    }

    sum.b_us = time_arm(inject_skew ? "B_skew" : "B", [&]() {
        run_eager_chain(p_ls, be, cb, streams, skew_ptr, d_skew_sink);
    }, warmup, iters);
    std::printf("ARBENCH %s %s n %d total_us %.2f per_ar_us %.2f bitdiff %llu hangs 0\n",
                inject_skew ? "B_skew" : "B", payload_label, n_ar, sum.b_us, sum.b_us / (double) n_ar,
                (unsigned long long) diff_b);
    std::fflush(stdout);

    sum.c_us = time_arm(inject_skew ? "C_skew" : "C", [&]() {
        launch_graph_pair(execs, streams);
    }, warmup, iters);
    ggml_cuda_ar_lockstep_note_graph_replay(p_ls, n_ar);
    std::printf("ARBENCH %s %s n %d total_us %.2f per_ar_us %.2f bitdiff %llu hangs 0\n",
                inject_skew ? "C_skew" : "C", payload_label, n_ar, sum.c_us, sum.c_us / (double) n_ar,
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
// COPY_THRESHOLD=0) wraps the 2-slot pool across chunks 0 -> 2.
static uint64_t test_stock_multichunk_wrap(
        ggml_backend_t be[2],
        cudaStream_t   streams[2],
        HangWatchdog & watchdog) {
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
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
    ChainBuffers cb(be, 1, count);
    uint64_t diffs = 0;
    std::vector<float> expected(count), out[2];

    for (int it = 0; it < 10; ++it) {
        fill_stress_batch(cb, 0x77770000u + (uint32_t) it);
        for (int i = 0; i < count; ++i) {
            expected[i] = cb.h_init[0][i] + cb.h_init[1][i];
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
        cb.download_work(out);
        diffs += count_bitdiffs(out[0], expected, "multichunk_dev0", it == 0);
        diffs += count_bitdiffs(out[1], expected, "multichunk_dev1", it == 0);
    }

    ggml_cuda_ar_pipeline_free(p_mc);
    std::printf("UNIT stock_multichunk_wrap_2560KiB iters 10 bitdiff %llu\n",
                (unsigned long long) diffs);
    std::fflush(stdout);
    return diffs;
}

int main(int argc, char ** argv) {
    int  replays      = 10000;
    int  timing_iters = 50;
    int  timeout_s    = 60;
    bool check_gate   = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--replays") == 0 && i + 1 < argc) {
            replays = std::max(80, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            timing_iters = std::max(5, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) {
            timeout_s = std::max(5, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--check-gate") == 0) {
            check_gate = true;
        } else {
            std::fprintf(stderr, "Usage: %s [--replays N] [--iters N] [--timeout SEC] [--check-gate]\n", argv[0]);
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

    int clock_khz = 0;
    if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 1) != cudaSuccess || clock_khz <= 0) {
        clock_khz = 1500000;
    }
    const uint64_t cycles_per_us = (uint64_t) std::max(1, clock_khz / 1000);

    std::printf("INFO devices=%d p2p=%d/%d gpu1_clock_khz=%d replays=%d iters=%d\n",
                n_dev, can_p2p_01, can_p2p_10, clock_khz, replays, timing_iters);
    std::fflush(stdout);

    ggml_backend_t be[2] = { ggml_backend_cuda_init(0), ggml_backend_cuda_init(1) };
    if (!be[0] || !be[1]) {
        std::fprintf(stderr, "FAIL: ggml_backend_cuda_init failed\n");
        return 1;
    }

    auto * ctx0 = static_cast<ggml_backend_cuda_context *>(be[0]->context);
    auto * ctx1 = static_cast<ggml_backend_cuda_context *>(be[1]->context);
    cudaStream_t streams[2] = { ctx0->stream(), ctx1->stream() };

    const int devs[2] = { 0, 1 };

    // Arm A pipeline: stock (GGML_CUDA_AR_LOCKSTEP=0), FP32 wire, chunked < 1 MiB.
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "0");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "0");
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
    ggml_cuda_ar_pipeline * p_stock = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_stock || ggml_cuda_ar_pipeline_is_lockstep(p_stock)) {
        std::fprintf(stderr, "FAIL: stock pipeline init failed or unexpectedly lockstep\n");
        return 1;
    }

    // Arm B / C pipeline: lockstep (GGML_CUDA_AR_LOCKSTEP=1), FP32 wire, chunked < 1 MiB.
    set_env_var("GGML_CUDA_AR_LOCKSTEP", "1");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "0");
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", "1048576");
    ggml_cuda_ar_pipeline * p_ls = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_ls || !ggml_cuda_ar_pipeline_is_lockstep(p_ls)) {
        std::fprintf(stderr, "FAIL: lockstep pipeline init failed\n");
        return 1;
    }

    uint64_t * d_skew_sink = nullptr;
    CUDA_CK(cudaSetDevice(1));
    CUDA_CK(cudaMalloc(&d_skew_sink, sizeof(uint64_t)));

    HangWatchdog watchdog(timeout_s);
    uint64_t total_bitdiff = 0;

    // Primary benchmark shapes: 120 x 20 KiB (5120 floats) and 112 x 80 KiB (20480 floats).
    const SuiteSummary s_20k = run_suite(
        "20KiB", 5120, 120, replays, timing_iters, false,
        cycles_per_us, d_skew_sink, p_stock, p_ls, be, streams, watchdog, 20261128u);
    total_bitdiff += s_20k.total_bitdiff;

    const SuiteSummary s_80k = run_suite(
        "80KiB", 20480, 112, replays, timing_iters, false,
        cycles_per_us, d_skew_sink, p_stock, p_ls, be, streams, watchdog, 20261129u);
    total_bitdiff += s_80k.total_bitdiff;

    // Odd AR counts: n = 3 and n = 113 (exercises slot 2 wraparound).
    const int odd_replays = std::min(replays, 1600);
    const SuiteSummary s_odd3 = run_suite(
        "20KiB", 5120, 3, odd_replays, timing_iters, false,
        cycles_per_us, d_skew_sink, p_stock, p_ls, be, streams, watchdog, 20261130u);
    total_bitdiff += s_odd3.total_bitdiff;

    const SuiteSummary s_odd113 = run_suite(
        "20KiB", 5120, 113, odd_replays, timing_iters, false,
        cycles_per_us, d_skew_sink, p_stock, p_ls, be, streams, watchdog, 20261131u);
    total_bitdiff += s_odd113.total_bitdiff;

    // Injected ~500 us random skew on GPU1 every 7th AR (both even 120 and odd 113).
    const SuiteSummary s_skew120 = run_suite(
        "20KiB", 5120, 120, 5, 5, true,
        cycles_per_us, d_skew_sink, p_stock, p_ls, be, streams, watchdog, 20261132u);
    total_bitdiff += s_skew120.total_bitdiff;

    const SuiteSummary s_skew113 = run_suite(
        "20KiB", 5120, 113, 5, 5, true,
        cycles_per_us, d_skew_sink, p_stock, p_ls, be, streams, watchdog, 20261133u);
    total_bitdiff += s_skew113.total_bitdiff;

    // Stock multi-chunk wraparound check (Bug a).
    total_bitdiff += test_stock_multichunk_wrap(be, streams, watchdog);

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

    CUDA_CK(cudaSetDevice(1));
    CUDA_CK(cudaFree(d_skew_sink));
    ggml_cuda_ar_pipeline_free(p_ls);
    ggml_cuda_ar_pipeline_free(p_stock);
    set_env_var("GGML_CUDA_AR_LOCKSTEP", nullptr);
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
