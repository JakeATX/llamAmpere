#include "keep-warm.cuh"
#include "common.cuh"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// 1x32 polling kernel: lane 0 tracks elapsed SM cycles with clock64() and periodically reads
// the mapped pinned host stop flag, broadcasting the exit decision to the whole warp so all
// 32 lanes converge on __shfl_sync without warp divergence or PCIe polling floods.
static __global__ void k_ggml_cuda_keep_warm(
        const volatile int * stop_flag,
        uint64_t target_cycles,
        uint64_t poll_cycles) {
    uint64_t t0 = 0;
    uint64_t last_poll = 0;
    int done = 0;

    if (threadIdx.x == 0) {
        if (*stop_flag != 0) {
            done = 1;
        } else {
            t0 = (uint64_t) clock64();
            last_poll = t0;
        }
    }
    done = __shfl_sync(0xffffffffu, done, 0);

    while (!done) {
        if (threadIdx.x == 0) {
            const uint64_t now = (uint64_t) clock64();
            if (now - t0 >= target_cycles) {
                done = 1;
            } else if (now - last_poll >= poll_cycles) {
                last_poll = now;
                if (*stop_flag != 0) {
                    done = 1;
                }
            }
        }
        done = __shfl_sync(0xffffffffu, done, 0);
    }
}

namespace {

// Saves and restores the calling thread's physical CUDA device so keep-warm control calls
// never alter the active device of a model thread.
struct cuda_device_guard {
    int  prev    = -1;
    bool restore = false;
    bool ok      = false;

    explicit cuda_device_guard(int phys_dev) {
        if (cudaGetDevice(&prev) == cudaSuccess) {
            if (prev == phys_dev) {
                ok = true;
            } else if (cudaSetDevice(phys_dev) == cudaSuccess) {
                ok = true;
                restore = true;
            } else {
                (void) cudaGetLastError();
            }
        } else {
            (void) cudaGetLastError();
            if (cudaSetDevice(phys_dev) == cudaSuccess) {
                ok = true;
            } else {
                (void) cudaGetLastError();
            }
        }
    }

    ~cuda_device_guard() {
        if (restore) {
            (void) cudaSetDevice(prev);
        }
    }
};

struct keep_warm_manager {
    // Lock order: api_mu -> state_mu, api_mu -> ref_mu. Never nested in reverse.
    std::mutex              api_mu;
    std::mutex              state_mu;
    std::condition_variable cv;

    // Owned by api_mu; immutable while worker is running.
    bool                 initialized  = false;
    bool                 stream_dirty = false;
    int                  device       = -1;
    int                  phys_device  = -1;
    int                  clock_khz    = 1500000;
    cudaStream_t         stream       = nullptr;
    cudaEvent_t          slice_done   = nullptr;
    volatile int *       host_flag    = nullptr;
    const volatile int * dev_flag     = nullptr;
    std::thread          worker;

    // Owned by state_mu.
    bool active = false;
    std::chrono::steady_clock::time_point deadline{};

    // Owned by ref_mu.
    std::mutex ref_mu;
    int        backend_refs[GGML_CUDA_MAX_DEVICES] = {};
    int        total_backend_refs = 0;

    ~keep_warm_manager() {
        // Normal callers clean up in stop() / ggml_backend_cuda_free() before process exit.
        // Guard against terminating if a standalone caller leaves the worker running at exit.
        if (worker.joinable()) {
            {
                std::lock_guard<std::mutex> lock(state_mu);
                active = false;
            }
            if (host_flag != nullptr) {
                *host_flag = 1;
                std::atomic_thread_fence(std::memory_order_seq_cst);
            }
            cv.notify_all();
#if defined(_WIN32)
            // Do not join inside DllMain / static teardown under the Windows loader lock.
            worker.detach();
#else
            worker.join();
#endif
        }
    }

    void stop_worker_locked() {
        {
            std::lock_guard<std::mutex> lock(state_mu);
            active = false;
        }
        if (host_flag != nullptr) {
            *host_flag = 1;
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        cv.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
        if (stream_dirty && initialized && stream != nullptr) {
            cuda_device_guard guard(phys_device);
            if (guard.ok) {
                (void) cudaStreamSynchronize(stream);
                (void) cudaGetLastError();
            }
            stream_dirty = false;
        }
    }

    void destroy_resources_locked() {
        stop_worker_locked();
        if (!initialized) {
            return;
        }
        {
            cuda_device_guard guard(phys_device);
            if (slice_done != nullptr) {
                (void) cudaEventDestroy(slice_done);
                slice_done = nullptr;
            }
            if (stream != nullptr) {
                (void) cudaStreamDestroy(stream);
                stream = nullptr;
            }
            if (host_flag != nullptr) {
                (void) cudaFreeHost(const_cast<int *>(host_flag));
                host_flag = nullptr;
                dev_flag  = nullptr;
            }
            (void) cudaGetLastError();
        }
        initialized  = false;
        stream_dirty = false;
        device       = -1;
        phys_device  = -1;
        clock_khz    = 1500000;
    }

    bool ensure_resources_locked(int dev) {
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (dev < 0 || dev >= info.device_count) {
            GGML_LOG_WARN("%s: invalid CUDA device %d (count=%d)\n", __func__, dev, info.device_count);
            return false;
        }

        const int phys = info.devices[dev].physical_device;
        if (initialized && device == dev && phys_device == phys) {
            return true;
        }
        if (initialized) {
            destroy_resources_locked();
        }

        cuda_device_guard guard(phys);
        if (!guard.ok) {
            GGML_LOG_WARN("%s: failed to select CUDA device %d (physical %d)\n", __func__, dev, phys);
            return false;
        }

        int can_map = 0;
        cudaError_t err = cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, phys);
        if (err != cudaSuccess || can_map == 0) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("%s: device %d does not support mapped pinned host memory; keep-warm disabled\n",
                          __func__, dev);
            return false;
        }

        int clk_khz = 0;
        err = cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, phys);
        if (err != cudaSuccess || clk_khz <= 0) {
            (void) cudaGetLastError();
            clk_khz = 1500000;
        }

        int low_prio  = 0;
        int high_prio = 0;
        err = cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            low_prio = 0;
        }

        cudaStream_t new_stream = nullptr;
        err = cudaStreamCreateWithPriority(&new_stream, cudaStreamNonBlocking, low_prio);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("%s: cudaStreamCreateWithPriority failed on device %d: %s\n",
                          __func__, dev, cudaGetErrorString(err));
            return false;
        }

        cudaEvent_t new_event = nullptr;
        err = cudaEventCreateWithFlags(&new_event, cudaEventDisableTiming);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaStreamDestroy(new_stream);
            GGML_LOG_WARN("%s: cudaEventCreateWithFlags failed on device %d: %s\n",
                          __func__, dev, cudaGetErrorString(err));
            return false;
        }

        void * raw_host = nullptr;
        err = cudaHostAlloc(&raw_host, sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable);
        if (err != cudaSuccess || raw_host == nullptr) {
            (void) cudaGetLastError();
            (void) cudaEventDestroy(new_event);
            (void) cudaStreamDestroy(new_stream);
            GGML_LOG_WARN("%s: cudaHostAlloc failed on device %d: %s\n",
                          __func__, dev, cudaGetErrorString(err));
            return false;
        }

        void * raw_dev = nullptr;
        err = cudaHostGetDevicePointer(&raw_dev, raw_host, 0);
        if (err != cudaSuccess || raw_dev == nullptr) {
            (void) cudaGetLastError();
            (void) cudaFreeHost(raw_host);
            (void) cudaEventDestroy(new_event);
            (void) cudaStreamDestroy(new_stream);
            GGML_LOG_WARN("%s: cudaHostGetDevicePointer failed on device %d: %s\n",
                          __func__, dev, cudaGetErrorString(err));
            return false;
        }

        volatile int * new_host_flag = static_cast<volatile int *>(raw_host);
        *new_host_flag = 0;
        std::atomic_thread_fence(std::memory_order_seq_cst);

        device       = dev;
        phys_device  = phys;
        clock_khz    = clk_khz;
        stream       = new_stream;
        slice_done   = new_event;
        host_flag    = new_host_flag;
        dev_flag     = static_cast<const volatile int *>(raw_dev);
        initialized  = true;
        stream_dirty = false;
        return true;
    }

    void worker_loop() {
        const int                  phys    = phys_device;
        const int                  clk_khz = clock_khz;
        const cudaStream_t         st      = stream;
        const cudaEvent_t          ev      = slice_done;
        const volatile int *       d_flag  = dev_flag;
        const volatile int *       h_flag  = host_flag;

        if (cudaSetDevice(phys) != cudaSuccess) {
            (void) cudaGetLastError();
            std::lock_guard<std::mutex> lock(state_mu);
            active = false;
            return;
        }

        // Poll the mapped host flag every ~50 us on the GPU for sub-millisecond stop latency.
        const uint64_t poll_cycles = (uint64_t) (clk_khz / 20 > 1000 ? clk_khz / 20 : 1000);
        constexpr double SLICE_MS  = 50.0;

        bool launched_any = false;

        while (true) {
            double slice_ms = 0.0;
            {
                std::lock_guard<std::mutex> lock(state_mu);
                if (!active) {
                    break;
                }
                const auto now = std::chrono::steady_clock::now();
                const double remaining_ms = std::chrono::duration<double, std::milli>(deadline - now).count();
                if (remaining_ms <= 0.0) {
                    // Atomically clear active under state_mu so a concurrent start() cannot
                    // extend deadline after we decided to exit.
                    active = false;
                    break;
                }
                slice_ms = remaining_ms < SLICE_MS ? remaining_ms : SLICE_MS;
            }
            if (*h_flag != 0) {
                break;
            }

            const uint64_t raw_cycles = (uint64_t) (slice_ms * (double) clk_khz);
            const uint64_t target_cycles = raw_cycles > 1ull ? raw_cycles : 1ull;

            k_ggml_cuda_keep_warm<<<1, 32, 0, st>>>(d_flag, target_cycles, poll_cycles);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) {
                GGML_LOG_WARN("%s: keep-warm kernel launch failed: %s\n", __func__, cudaGetErrorString(err));
                break;
            }
            launched_any = true;

            err = cudaEventRecord(ev, st);
            if (err != cudaSuccess) {
                (void) cudaGetLastError();
                break;
            }

            // Wait for the ~50 ms slice using event queries and cv.wait_for so the host thread
            // does not busy-spin a CPU core while idle, yet wakes immediately on stop().
            bool slice_ok = false;
            while (true) {
                err = cudaEventQuery(ev);
                if (err == cudaSuccess) {
                    slice_ok = true;
                    break;
                }
                if (err != cudaErrorNotReady) {
                    (void) cudaGetLastError();
                    break;
                }
                if (*h_flag != 0) {
                    break;
                }
                std::unique_lock<std::mutex> lock(state_mu);
                if (!active) {
                    break;
                }
                cv.wait_for(lock, std::chrono::milliseconds(1), [this] { return !active; });
                if (!active) {
                    break;
                }
            }

            if (!slice_ok) {
                break;
            }
        }

        if (launched_any) {
            (void) cudaStreamSynchronize(st);
            (void) cudaGetLastError();
        }

        {
            std::lock_guard<std::mutex> lock(state_mu);
            active = false;
        }
    }

    bool start(int dev, double seconds) {
        if (!(seconds > 0.0) || !std::isfinite(seconds)) {
            return false;
        }

        constexpr double MAX_SECONDS = 86400.0 * 365.0;
        const double clamped = seconds > MAX_SECONDS ? MAX_SECONDS : seconds;
        const auto new_deadline = std::chrono::steady_clock::now() +
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(clamped));

        std::lock_guard<std::mutex> api_lock(api_mu);

        // Extend deadline in place if already warming the same device.
        if (initialized && device == dev && worker.joinable()) {
            std::lock_guard<std::mutex> lock(state_mu);
            if (active) {
                deadline = new_deadline;
                return true;
            }
        }

        // Join an expired worker or stop a different device before launching again.
        if (worker.joinable()) {
            stop_worker_locked();
        }

        if (!ensure_resources_locked(dev)) {
            return false;
        }

        *host_flag = 0;
        std::atomic_thread_fence(std::memory_order_seq_cst);

        {
            std::lock_guard<std::mutex> lock(state_mu);
            deadline = new_deadline;
            active   = true;
        }
        stream_dirty = true;

        try {
            worker = std::thread(&keep_warm_manager::worker_loop, this);
        } catch (const std::exception & e) {
            {
                std::lock_guard<std::mutex> lock(state_mu);
                active = false;
            }
            stream_dirty = false;
            GGML_LOG_WARN("%s: failed to start keep-warm thread: %s\n", __func__, e.what());
            return false;
        }
        return true;
    }

    void stop() {
        std::lock_guard<std::mutex> api_lock(api_mu);
        stop_worker_locked();
    }

    void on_backend_init(int dev) {
        std::lock_guard<std::mutex> lock(ref_mu);
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            ++backend_refs[dev];
        }
        ++total_backend_refs;
    }

    void on_backend_free(int dev) {
        bool maybe_cleanup = false;
        {
            std::lock_guard<std::mutex> lock(ref_mu);
            if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES && backend_refs[dev] > 0) {
                --backend_refs[dev];
            }
            if (total_backend_refs > 0) {
                --total_backend_refs;
            }
            const bool dev_zero = dev >= 0 && dev < GGML_CUDA_MAX_DEVICES && backend_refs[dev] == 0;
            maybe_cleanup = dev_zero || total_backend_refs == 0;
        }
        if (!maybe_cleanup) {
            return;
        }

        std::lock_guard<std::mutex> api_lock(api_mu);
        if (!initialized && !worker.joinable()) {
            return;
        }
        bool should_cleanup = false;
        {
            std::lock_guard<std::mutex> lock(ref_mu);
            const bool dev_zero = device >= 0 && device < GGML_CUDA_MAX_DEVICES && backend_refs[device] == 0;
            should_cleanup = (device == dev && dev_zero) || total_backend_refs == 0;
        }
        if (should_cleanup) {
            destroy_resources_locked();
        }
    }
};

static keep_warm_manager & get_keep_warm_manager() {
    static keep_warm_manager mgr;
    return mgr;
}

} // namespace

bool ggml_backend_cuda_keep_warm_start(int device, double seconds) {
    return get_keep_warm_manager().start(device, seconds);
}

void ggml_backend_cuda_keep_warm_stop(void) {
    get_keep_warm_manager().stop();
}

void ggml_cuda_keep_warm_on_backend_init(int device) {
    get_keep_warm_manager().on_backend_init(device);
}

void ggml_cuda_keep_warm_on_backend_free(int device) {
    get_keep_warm_manager().on_backend_free(device);
}

#else // GGML_USE_HIP || GGML_USE_MUSA

bool ggml_backend_cuda_keep_warm_start(int device, double seconds) {
    GGML_UNUSED(device);
    GGML_UNUSED(seconds);
    return false;
}

void ggml_backend_cuda_keep_warm_stop(void) {
}

void ggml_cuda_keep_warm_on_backend_init(int device) {
    GGML_UNUSED(device);
}

void ggml_cuda_keep_warm_on_backend_free(int device) {
    GGML_UNUSED(device);
}

#endif
