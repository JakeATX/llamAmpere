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
            std::printf("UNIT wire_q8 %s ls=%d bitdiff %llu rel_rmse %.5f\n",
                        qc.name, ls, (unsigned long long) diffs, rel_rmse);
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

    for (int ls = 0; ls < 2; ++ls) {
        const char * arm = ls ? "lockstep" : "stock";
        set_env_var("GGML_CUDA_AR_LOCKSTEP", ls ? "1" : "0");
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
            const uint32_t want     = (ls || ggml_cuda_ar_pipeline_is_p2p(p_to)) ? (1u << 8) : 1u; // rank 0 only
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
    set_env_var("GGML_CUDA_AR_LOCKSTEP", nullptr);
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", nullptr);
    set_env_var("GGML_CUDA_AR_COPY_THRESHOLD", nullptr);
    return fails;
}

int main(int argc, char ** argv) {
    int  replays      = 10000;
    int  timing_iters = 50;
    int  timeout_s    = 60;
    bool check_gate   = false;
    bool neg_control  = false;
    bool to_control   = false;
    bool tagged_only  = false;
    bool wire_q8_only = false;
    bool p2p_only     = false;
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
        } else {
            std::fprintf(stderr, "Usage: %s [--replays N] [--iters N] [--timeout SEC] [--check-gate] [--neg-control] [--timeout-control] [--tagged] [--wire-q8] [--p2p]\n", argv[0]);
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

    // Verify the shipped default AllReduce config: Q8 wire and the AR pool are opt-in (flag-off since 9d9b25ebf),
    // so with the variables unset the pipeline must NOT use the lossy Q8 wire.
    set_env_var("GGML_CUDA_AR_Q8", nullptr);
    set_env_var("GGML_CUDA_TS_AR_POOL", nullptr);
    set_env_var("GGML_CUDA_AR_Q8_THRESHOLD", nullptr);
    ggml_cuda_ar_pipeline * p_def = ggml_cuda_ar_pipeline_init(devs, 2);
    if (!p_def || ggml_cuda_ar_pipeline_is_q8(p_def)) {
        std::fprintf(stderr, "FAIL: default pipeline init failed or Q8 wire active by default (must be opt-in)\n");
        return 1;
    }
    ggml_cuda_ar_pipeline_free(p_def);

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
    total_bitdiff += test_p2p(
        be, streams, watchdog, timing_iters, cycles_per_us, d_skew_sink,
        can_p2p_01 != 0 && can_p2p_10 != 0, /*require_p2p=*/ false);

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
