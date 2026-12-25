#include "llama-nano-graph-handshake.h"
#include "llama-impl.h"

#include "ggml-backend.h"

#include <chrono>
#include <cstring>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace {

static inline void hs_cpu_pause() {
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

static inline int64_t hs_steady_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static inline uint64_t hs_host_load_acq_u64(const volatile uint64_t * p) {
#if defined(_MSC_VER) && !defined(__clang__)
    const uint64_t v = *p;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

static inline void hs_host_store_rel_u64(volatile uint64_t * p, uint64_t v) {
#if defined(_MSC_VER) && !defined(__clang__)
    std::atomic_thread_fence(std::memory_order_release);
    *p = v;
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

static inline void hs_host_store_rel_u32(volatile uint32_t * p, uint32_t v) {
#if defined(_MSC_VER) && !defined(__clang__)
    std::atomic_thread_fence(std::memory_order_release);
    *p = v;
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

} // namespace

bool llama_nano_graph_handshake::enabled() {
    return ggml_nano_graph_handshake_enabled();
}

bool llama_nano_graph_handshake::fused_router_enabled() {
    return ggml_nano_fused_router_enabled();
}

llama_nano_graph_handshake::llama_nano_graph_handshake() = default;

llama_nano_graph_handshake::~llama_nano_graph_handshake() {
    shutdown();
}

bool llama_nano_graph_handshake::init(int device, compute_cb cb, uint32_t timeout_ms) {
    shutdown();

    if (!enabled() || !cb) {
        return false;
    }

    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (reg == nullptr) {
        return false;
    }

    fn_alloc_  = reinterpret_cast<fn_alloc_t>(ggml_backend_reg_get_proc_address(reg, "ggml_nano_hs_alloc"));
    fn_free_   = reinterpret_cast<fn_free_t>(ggml_backend_reg_get_proc_address(reg, "ggml_nano_hs_free"));
    fn_signal_ = reinterpret_cast<fn_signal_t>(ggml_backend_reg_get_proc_address(reg, "ggml_nano_hs_launch_signal"));
    fn_wait_   = reinterpret_cast<fn_wait_t>(ggml_backend_reg_get_proc_address(reg, "ggml_nano_hs_launch_wait_combine"));
    if (!fn_alloc_ || !fn_free_ || !fn_signal_ || !fn_wait_) {
        LLAMA_LOG_WARN("%s: [NANO-HS] CUDA backend missing handshake proc addresses; staying off\n", __func__);
        return false;
    }

    ggml_nano_hs_ctrl * h_ctrl = nullptr;
    ggml_nano_hs_ctrl * d_ctrl = nullptr;
    const int rc = fn_alloc_(device, &h_ctrl, &d_ctrl);
    if (rc != 0 || h_ctrl == nullptr || d_ctrl == nullptr) {
        LLAMA_LOG_WARN("%s: [NANO-HS] mapped control block allocation failed (rc=%d)\n", __func__, rc);
        return false;
    }

    host_ctrl_ = h_ctrl;
    dev_ctrl_  = d_ctrl;
    cb_        = std::move(cb);

    hs_host_store_rel_u32(&host_ctrl_->timeout_ms, timeout_ms > 0u ? timeout_ms : GGML_NANO_HS_DEFAULT_TIMEOUT);
    hs_host_store_rel_u32(&host_ctrl_->abort_flag, 0u);
    hs_host_store_rel_u32(&host_ctrl_->trap_on_timeout, 0u);

    stop_.store(false, std::memory_order_release);
    paused_.store(false, std::memory_order_release);
    step_seq_.store(0, std::memory_order_release);
    host_jobs_served_.store(0, std::memory_order_release);
    host_zero_jobs_.store(0, std::memory_order_release);
    host_errors_.store(0, std::memory_order_release);
    spin_until_us_.store(hs_steady_us() + 20000, std::memory_order_release);
    active_.store(true, std::memory_order_release);

    listener_ = std::thread([this]() { listener_loop(); });
    return true;
}

void llama_nano_graph_handshake::shutdown() {
    if (host_ctrl_ != nullptr) {
        // Release any GPU wait kernel immediately so teardown never deadlocks.
        hs_host_store_rel_u32(&host_ctrl_->abort_flag, 1u);
    }
    stop_.store(true, std::memory_order_release);
    active_.store(false, std::memory_order_release);
    wake_cv_.notify_all();
    if (listener_.joinable()) {
        listener_.join();
    }
    if (host_ctrl_ != nullptr && fn_free_ != nullptr) {
        fn_free_(host_ctrl_);
    }
    host_ctrl_ = nullptr;
    dev_ctrl_  = nullptr;
    cb_        = {};
}

uint64_t llama_nano_graph_handshake::begin_step(int32_t n_tokens, int32_t n_layers) {
    if (!active_.load(std::memory_order_acquire) || host_ctrl_ == nullptr) {
        return 0;
    }
    const uint64_t ep = step_seq_.fetch_add(1, std::memory_order_acq_rel) + 1ULL;
    host_ctrl_->step_n_tokens = n_tokens;
    host_ctrl_->step_n_layers = n_layers;
    hs_host_store_rel_u64(&host_ctrl_->host_step_epoch, ep);

    // Keep listener spinning actively across the upcoming graph execution window.
    spin_until_us_.store(hs_steady_us() + 50000, std::memory_order_release);
    wake_cv_.notify_one();
    return ep;
}

int llama_nano_graph_handshake::enqueue_signal(
        void          * cuda_stream,
        const int32_t * d_expert_ids,
        const float   * d_expert_wts,
        const float   * d_latent_in,
        int32_t         layer_id,
        uint32_t        layer_ordinal,
        int32_t         n_tokens,
        int32_t         n_routes,
        int32_t         latent_dim,
        uint32_t        req_flags) const {
    if (!active_.load(std::memory_order_acquire) || fn_signal_ == nullptr || dev_ctrl_ == nullptr) {
        return -1;
    }
    return fn_signal_(cuda_stream, dev_ctrl_, d_expert_ids, d_expert_wts, d_latent_in,
                      layer_id, layer_ordinal, n_tokens, n_routes, latent_dim, req_flags);
}

int llama_nano_graph_handshake::enqueue_wait_combine(
        void        * cuda_stream,
        const float * d_vram_accum,
        const float * d_norm_w,
        float       * d_out,
        uint32_t      layer_ordinal,
        int32_t       n_tokens,
        int32_t       latent_dim,
        float         rms_eps) const {
    if (!active_.load(std::memory_order_acquire) || fn_wait_ == nullptr || dev_ctrl_ == nullptr) {
        return -1;
    }
    return fn_wait_(cuda_stream, dev_ctrl_, d_vram_accum, d_norm_w, d_out,
                    layer_ordinal, n_tokens, latent_dim, rms_eps);
}

void llama_nano_graph_handshake::set_timeout_ms(uint32_t timeout_ms) {
    if (host_ctrl_ != nullptr) {
        hs_host_store_rel_u32(&host_ctrl_->timeout_ms, timeout_ms > 0u ? timeout_ms : GGML_NANO_HS_DEFAULT_TIMEOUT);
    }
}

void llama_nano_graph_handshake::set_abort(bool abort) {
    if (host_ctrl_ != nullptr) {
        hs_host_store_rel_u32(&host_ctrl_->abort_flag, abort ? 1u : 0u);
    }
}

void llama_nano_graph_handshake::set_paused(bool paused) {
    paused_.store(paused, std::memory_order_release);
    if (!paused) {
        spin_until_us_.store(hs_steady_us() + 50000, std::memory_order_release);
        wake_cv_.notify_one();
    }
}

void llama_nano_graph_handshake::clear_gpu_error() {
    if (host_ctrl_ != nullptr) {
        hs_host_store_rel_u64(&host_ctrl_->gpu_error_ticket, 0ULL);
    }
}

bool llama_nano_graph_handshake::has_gpu_error() const {
    if (host_ctrl_ == nullptr) {
        return false;
    }
    return hs_host_load_acq_u64(&host_ctrl_->gpu_error_ticket) != 0ULL;
}

llama_nano_hs_stats llama_nano_graph_handshake::get_stats() const {
    llama_nano_hs_stats st;
    if (host_ctrl_ != nullptr) {
        st.gpu_signals      = hs_host_load_acq_u64(&host_ctrl_->gpu_signals);
        st.gpu_waits        = hs_host_load_acq_u64(&host_ctrl_->gpu_waits);
        st.gpu_timeouts     = hs_host_load_acq_u64(&host_ctrl_->gpu_timeouts);
        st.gpu_zero_skips   = hs_host_load_acq_u64(&host_ctrl_->gpu_zero_skips);
        st.gpu_wait_ns      = hs_host_load_acq_u64(&host_ctrl_->gpu_wait_ns);
        st.gpu_error_ticket = hs_host_load_acq_u64(&host_ctrl_->gpu_error_ticket);
    }
    st.host_jobs_served = host_jobs_served_.load(std::memory_order_acquire);
    st.host_zero_jobs   = host_zero_jobs_.load(std::memory_order_acquire);
    st.host_errors      = host_errors_.load(std::memory_order_acquire);
    return st;
}

void llama_nano_graph_handshake::listener_loop() {
    uint64_t last_served = 0;
    uint32_t idle_spins  = 0;

    while (!stop_.load(std::memory_order_acquire)) {
        if (paused_.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(wake_mtx_);
            wake_cv_.wait_for(lk, std::chrono::milliseconds(1), [this]() {
                return stop_.load(std::memory_order_acquire) || !paused_.load(std::memory_order_acquire);
            });
            continue;
        }

        const uint64_t req = hs_host_load_acq_u64(&host_ctrl_->req_ticket);
        if (req > last_served) {
            idle_spins = 0;
            std::atomic_thread_fence(std::memory_order_acquire);

            const int32_t slot_idx = host_ctrl_->req_slot_idx;
            if (slot_idx >= 0 && slot_idx < GGML_NANO_HS_SLOTS) {
                ggml_nano_hs_slot * slot = &host_ctrl_->slots[slot_idx];
                // Wait briefly if slot_req_ticket lags ctrl->req_ticket (defensive ordering check).
                while (hs_host_load_acq_u64(&slot->req_ticket) < req && !stop_.load(std::memory_order_acquire)) {
                    hs_cpu_pause();
                }
                if (stop_.load(std::memory_order_acquire)) {
                    break;
                }
                std::atomic_thread_fence(std::memory_order_acquire);

                const int32_t layer_id   = slot->layer_id;
                const int32_t n_tokens   = slot->n_tokens;
                const int32_t n_routes   = slot->n_routes;
                const int32_t latent_dim = slot->latent_dim;

                uint32_t status = GGML_NANO_HS_STATUS_HOST_ERROR;
                if (n_tokens >= 1 && n_tokens <= GGML_NANO_HS_MAX_TOKENS &&
                        n_routes >= 0 && n_routes <= GGML_NANO_HS_MAX_ROUTES &&
                        latent_dim >= 1 && latent_dim <= GGML_NANO_HS_MAX_LATENT) {
                    try {
                        const bool has_contrib = cb_(
                            layer_id, n_tokens, n_routes, latent_dim,
                            slot->expert_ids, slot->expert_wts, slot->latent_in, slot->partial_out);
                        if (has_contrib) {
                            status = GGML_NANO_HS_STATUS_OK;
                        } else {
                            status = GGML_NANO_HS_STATUS_ZERO;
                            host_zero_jobs_.fetch_add(1, std::memory_order_relaxed);
                        }
                    } catch (...) {
                        status = GGML_NANO_HS_STATUS_HOST_ERROR;
                        host_errors_.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    host_errors_.fetch_add(1, std::memory_order_relaxed);
                }

                // Release fence: guarantee all writes to slot->partial_out and cpu_status
                // are globally visible over PCIe before GPU observes slot->done_ticket.
                slot->cpu_status = status;
                host_ctrl_->last_cpu_status = status;
                std::atomic_thread_fence(std::memory_order_release);
                hs_host_store_rel_u64(&slot->done_ticket, req);
                hs_host_store_rel_u64(&host_ctrl_->done_ticket, req);

                last_served = req;
                host_jobs_served_.fetch_add(1, std::memory_order_relaxed);
                // Refresh active spin window while a multi-layer graph is in flight.
                spin_until_us_.store(hs_steady_us() + 20000, std::memory_order_relaxed);
            } else {
                // Malformed slot index: still advance to avoid wedging listener.
                host_errors_.fetch_add(1, std::memory_order_relaxed);
                last_served = req;
            }
            continue;
        }

        if (++idle_spins < 4096u || hs_steady_us() < spin_until_us_.load(std::memory_order_relaxed)) {
            hs_cpu_pause();
            continue;
        }

        std::unique_lock<std::mutex> lk(wake_mtx_);
        wake_cv_.wait_for(lk, std::chrono::microseconds(250), [this, last_served]() {
            return stop_.load(std::memory_order_acquire) ||
                   hs_host_load_acq_u64(&host_ctrl_->req_ticket) > last_served ||
                   hs_steady_us() < spin_until_us_.load(std::memory_order_relaxed);
        });
        idle_spins = 0;
    }
}
