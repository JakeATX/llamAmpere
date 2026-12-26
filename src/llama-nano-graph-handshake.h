#pragma once

// Host-side controller for the zero-copy mapped-memory GPU<->CPU spin handshake
// inside an unbroken Mistral 5 NemoChonk Nano decode CUDA graph.
//
// Design properties:
//   - Zero cudaStreamSynchronize between layers or across graph replays.
//   - Zero host CUDA API calls on the listener thread (eliminates driver-lock deadlocks).
//   - Acquire/release atomic fences paired with device __threadfence_system() + __ldcv.
//   - Configurable watchdog timeout and host abort flag so errors never hang the GPU.
//   - Resolves CUDA backend symbols via ggml_backend_reg_get_proc_address("CUDA", ...)
//     for full portability across shared/static, Linux/Windows, and CPU-only builds.

#include "llama.h"
#include "ggml-nano-graph-sync.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>

struct llama_nano_hs_stats {
    uint64_t gpu_signals      = 0;
    uint64_t gpu_waits        = 0;
    uint64_t gpu_timeouts     = 0;
    uint64_t gpu_zero_skips   = 0;
    uint64_t gpu_wait_ns      = 0;
    uint64_t gpu_error_ticket = 0;
    uint64_t host_jobs_served = 0;
    uint64_t host_zero_jobs   = 0;
    uint64_t host_errors      = 0;
};

class LLAMA_API llama_nano_graph_handshake {
public:
    // Callback invoked on the host listener thread when GPU signals a MoE layer.
    // Returns true if CPU wrote partial_out[n_tokens * latent_dim];
    // returns false if all routed experts were VRAM-resident (GPU skips PCIe output read).
    using compute_cb = std::function<bool(
        int32_t         layer_id,
        int32_t         n_tokens,
        int32_t         n_routes,
        int32_t         latent_dim,
        const int32_t * expert_ids,
        const float   * expert_wts,
        const float   * latent_in,
        float         * partial_out)>;

    static bool enabled();
    static bool fused_router_enabled();

    llama_nano_graph_handshake();
    ~llama_nano_graph_handshake();

    llama_nano_graph_handshake(const llama_nano_graph_handshake &) = delete;
    llama_nano_graph_handshake & operator=(const llama_nano_graph_handshake &) = delete;

    // Allocates pinned mapped control block on `device` and starts the low-latency listener thread.
    // Returns false if LLAMA_NANO_GRAPH_HANDSHAKE=0 / LLAMA_DEFAULTS=legacy or CUDA backend unavailable.
    bool init(int device, compute_cb cb, uint32_t timeout_ms = GGML_NANO_HS_DEFAULT_TIMEOUT);

    // Signals abort, stops listener thread cleanly, and releases mapped memory.
    void shutdown();

    bool is_active() const { return active_.load(std::memory_order_acquire); }

    // Called immediately before cudaGraphLaunch (or eager step launch).
    // Wakes the host listener into low-latency spin mode with zero stream synchronization.
    uint64_t begin_step(int32_t n_tokens, int32_t n_layers);

    // Enqueues the graph-capture-safe GPU signal kernel (before attention).
    int enqueue_signal(
        void          * cuda_stream,
        const int32_t * d_expert_ids,
        const float   * d_expert_wts,
        const float   * d_latent_in,
        int32_t         layer_id,
        uint32_t        layer_ordinal,
        int32_t         n_tokens,
        int32_t         n_routes,
        int32_t         latent_dim,
        uint32_t        req_flags = GGML_NANO_HS_FLAG_NONE) const;

    // Enqueues the graph-capture-safe GPU wait + combine (+ optional fused RMSNorm) kernel.
    int enqueue_wait_combine(
        void        * cuda_stream,
        const float * d_vram_accum,
        const float * d_norm_w,
        float       * d_out,
        uint32_t      layer_ordinal,
        int32_t       n_tokens,
        int32_t       latent_dim,
        float         rms_eps = 1e-5f) const;

    // Watchdog & fault-injection controls.
    void set_timeout_ms(uint32_t timeout_ms);
    void set_abort(bool abort);
    void set_paused(bool paused);
    void clear_gpu_error();

    bool has_gpu_error() const;
    llama_nano_hs_stats get_stats() const;

    ggml_nano_hs_ctrl * host_ctrl() const { return host_ctrl_; }
    ggml_nano_hs_ctrl * dev_ctrl()  const { return dev_ctrl_; }

private:
    using fn_alloc_t  = int  (*)(int, ggml_nano_hs_ctrl **, ggml_nano_hs_ctrl **);
    using fn_free_t   = void (*)(ggml_nano_hs_ctrl *);
    using fn_signal_t = int  (*)(void *, ggml_nano_hs_ctrl *, const int32_t *, const float *, const float *,
                                 int32_t, uint32_t, int32_t, int32_t, int32_t, uint32_t);
    using fn_wait_t   = int  (*)(void *, ggml_nano_hs_ctrl *, const float *, const float *, float *,
                                 uint32_t, int32_t, int32_t, float);

    void listener_loop();

    fn_alloc_t  fn_alloc_  = nullptr;
    fn_free_t   fn_free_   = nullptr;
    fn_signal_t fn_signal_ = nullptr;
    fn_wait_t   fn_wait_   = nullptr;

    ggml_nano_hs_ctrl * host_ctrl_ = nullptr;
    ggml_nano_hs_ctrl * dev_ctrl_  = nullptr;
    compute_cb          cb_;

    std::atomic<bool>     active_{false};
    std::atomic<bool>     stop_{false};
    std::atomic<bool>     paused_{false};
    std::atomic<uint64_t> step_seq_{0};
    std::atomic<int64_t>  spin_until_us_{0};
    std::atomic<uint64_t> host_jobs_served_{0};
    std::atomic<uint64_t> host_zero_jobs_{0};
    std::atomic<uint64_t> host_errors_{0};

    std::mutex              wake_mtx_;
    std::condition_variable wake_cv_;
    std::thread             listener_;
};
