#pragma once

// Zero-copy mapped-memory GPU<->CPU spin handshake and fused router + latent_down
// decode projection for Mistral 5 NemoChonk Nano (T = 1..8, CUDA graph capture safe).
//
// Kill switches (default ON unless explicitly set to 0 or LLAMA_DEFAULTS=legacy):
//   LLAMA_NANO_GRAPH_HANDSHAKE=0  disables the zero-copy graph-safe spin handshake
//   LLAMA_NANO_FUSED_ROUTER=0     disables fused router + latent_down dual projection
//   LLAMA_DEFAULTS=legacy         disables both unless individually forced to 1

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-defaults.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <cstdlib>
extern "C" {
#endif

#define GGML_NANO_HS_SLOTS            4
#define GGML_NANO_HS_MAX_TOKENS       8
#define GGML_NANO_HS_MAX_ROUTES       80   // up to T=8 * K=10 active routes
#define GGML_NANO_HS_MAX_LATENT       1024 // covers Nano L=768 with headroom
#define GGML_NANO_HS_DEFAULT_TIMEOUT  2000 // ms watchdog limit (never deadlocks GPU)

// Host-to-GPU completion status values stored in slot->cpu_status.
#define GGML_NANO_HS_STATUS_OK          0u // CPU wrote partial_out[n_tokens * latent_dim]
#define GGML_NANO_HS_STATUS_ZERO        1u // no CPU experts routed: GPU skips zero-copy read
#define GGML_NANO_HS_STATUS_HOST_ERROR  2u // host encountered an error; GPU treats partial as 0

// Request flags passed to the GPU signal kernel.
#define GGML_NANO_HS_FLAG_NONE          0u
#define GGML_NANO_HS_FLAG_SKIP_HOST     1u // all experts resident in VRAM; skip waking host

// Monotonic 64-bit ticket encoding: (step_epoch << 16) | (layer_ordinal + 1).
// Guarantees strictly unique, increasing tickets across unlimited CUDA graph replays
// without mutating or re-capturing graph kernel parameters.
static inline uint64_t ggml_nano_hs_make_ticket(uint64_t step_epoch, uint32_t layer_ordinal) {
    return (step_epoch << 16) | (uint64_t) ((layer_ordinal & 0xFFFFu) + 1u);
}

#if defined(__cplusplus)
#define GGML_NANO_HS_ALIGN64 alignas(64)
#define GGML_NANO_HS_ALIGN16 alignas(16)
#else
#define GGML_NANO_HS_ALIGN64 _Alignas(64)
#define GGML_NANO_HS_ALIGN16 _Alignas(16)
#endif

// Per-slot zero-copy exchange buffer inside pinned mapped host memory.
// Header fields occupy separate 64-byte cache lines by writer ownership (GPU vs CPU)
// to avoid PCIe/coherent false sharing during concurrent overlap.
struct GGML_NANO_HS_ALIGN64 ggml_nano_hs_slot {
    // Cache line 0: GPU-written request metadata and doorbell (written before release fence).
    GGML_NANO_HS_ALIGN64 uint64_t req_ticket;
    int32_t  layer_id;
    int32_t  n_tokens;
    int32_t  n_routes;
    int32_t  latent_dim;
    uint32_t req_flags;
    uint32_t pad_req[7];

    // Cache line 1: CPU-written completion doorbell and status (written after release fence).
    GGML_NANO_HS_ALIGN64 uint64_t done_ticket;
    uint32_t cpu_status;
    uint32_t pad_done[13];

    // 16-byte aligned payloads for vectorized GPU float4/int4 transfers.
    GGML_NANO_HS_ALIGN16 int32_t expert_ids[GGML_NANO_HS_MAX_ROUTES];
    GGML_NANO_HS_ALIGN16 float   expert_wts[GGML_NANO_HS_MAX_ROUTES];
    GGML_NANO_HS_ALIGN16 float   latent_in[GGML_NANO_HS_MAX_TOKENS * GGML_NANO_HS_MAX_LATENT];
    GGML_NANO_HS_ALIGN16 float   partial_out[GGML_NANO_HS_MAX_TOKENS * GGML_NANO_HS_MAX_LATENT];
};

// Top-level zero-copy mapped control block shared by host worker and GPU graph kernels.
struct GGML_NANO_HS_ALIGN64 ggml_nano_hs_ctrl {
    // Cache line 0: Host-to-GPU per-step control header (written ONLY by host).
    GGML_NANO_HS_ALIGN64 uint64_t host_step_epoch;
    int32_t  step_n_tokens;
    int32_t  step_n_layers;
    uint32_t abort_flag;
    uint32_t timeout_ms;
    uint32_t trap_on_timeout;
    uint32_t pad_host[7];

    // Cache line 1: GPU-to-Host global doorbell and stream-ordered step epoch (written ONLY by GPU).
    GGML_NANO_HS_ALIGN64 uint64_t req_ticket;
    uint64_t gpu_step_epoch;
    int32_t  req_layer_id;
    int32_t  req_slot_idx;
    int32_t  req_n_tokens;
    int32_t  req_n_routes;
    int32_t  req_latent_dim;
    uint32_t req_flags;
    uint32_t pad_gpu[4];

    // Cache line 2: Host-to-GPU global completion progress.
    GGML_NANO_HS_ALIGN64 uint64_t done_ticket;
    uint32_t last_cpu_status;
    uint32_t pad_cpu[13];

    // Cache line 3: GPU-written fault and telemetry counters (zero-cost outside timeout/join).
    GGML_NANO_HS_ALIGN64 uint64_t gpu_error_ticket;
    uint64_t gpu_signals;
    uint64_t gpu_waits;
    uint64_t gpu_timeouts;
    uint64_t gpu_zero_skips;
    uint64_t gpu_wait_ns;
    uint64_t pad_stat[2];

    // Ping-pong ring slots indexed by (layer_ordinal & (GGML_NANO_HS_SLOTS - 1)).
    struct ggml_nano_hs_slot slots[GGML_NANO_HS_SLOTS];
};

#ifdef __cplusplus
static_assert(sizeof(struct ggml_nano_hs_slot) % 64 == 0, "ggml_nano_hs_slot must be 64B aligned");
static_assert(sizeof(struct ggml_nano_hs_ctrl) % 64 == 0, "ggml_nano_hs_ctrl must be 64B aligned");
static_assert((GGML_NANO_HS_SLOTS & (GGML_NANO_HS_SLOTS - 1)) == 0, "GGML_NANO_HS_SLOTS must be power of two");
#endif

// C/CUDA backend entry points (implemented in ggml/src/ggml-cuda/nano-graph-sync.cu).
// Uses opaque stream pointer (cudaStream_t) so non-CUDA translation units can include this header cleanly.
GGML_BACKEND_API int ggml_nano_hs_alloc(
        int                       device,
        struct ggml_nano_hs_ctrl ** host_out,
        struct ggml_nano_hs_ctrl ** dev_out);

GGML_BACKEND_API void ggml_nano_hs_free(struct ggml_nano_hs_ctrl * host_ptr);

// Graph-capture-safe GPU signal kernel: packs [expert_ids, expert_wts, latent_in] into
// mapped slot (layer_ordinal & 3), issues __threadfence_system(), and publishes req_ticket
// BEFORE attention runs. Never synchronizes the stream.
GGML_BACKEND_API int ggml_nano_hs_launch_signal(
        void                     * cuda_stream,
        struct ggml_nano_hs_ctrl * dev_ctrl,
        const int32_t            * d_expert_ids,
        const float              * d_expert_wts,
        const float              * d_latent_in,
        int32_t                    layer_id,
        uint32_t                   layer_ordinal,
        int32_t                    n_tokens,
        int32_t                    n_routes,
        int32_t                    latent_dim,
        uint32_t                   req_flags);

// Graph-capture-safe GPU wait + residual combine (+ optional fused RMSNorm) kernel:
// spins on slot->done_ticket with __nanosleep and timeout/abort watchdog, loads CPU partial
// via cache-bypassing __ldcv, adds to d_vram_accum, and optionally applies RMSNorm with
// weight d_norm_w (when d_norm_w != NULL) in registers with zero extra memory round-trip.
GGML_BACKEND_API int ggml_nano_hs_launch_wait_combine(
        void                     * cuda_stream,
        struct ggml_nano_hs_ctrl * dev_ctrl,
        const float              * d_vram_accum,
        const float              * d_norm_w,
        float                    * d_out,
        uint32_t                   layer_ordinal,
        int32_t                    n_tokens,
        int32_t                    latent_dim,
        float                      rms_eps);

// Fused dual-output projection for NemoChonk decode (T = 1..8):
//   y0 [M0, T] = W0 [K, M0] * x [K, T]   (router logits, e.g. M0=512, F32/BF16/F16)
//   y1 [M1, T] = W1 [K, M1] * x [K, T]   (latent_down,   e.g. M1=768, BF16/F32/F16)
// Shares x loads across both matrices in one kernel launch with FP32 accumulation.
GGML_BACKEND_API int ggml_nano_fused_router_latent_launch(
        void          * cuda_stream,
        const void    * w0_data,
        enum ggml_type  w0_type,
        int64_t         w0_nb1,
        const void    * w1_data,
        enum ggml_type  w1_type,
        int64_t         w1_nb1,
        const float   * x_data,
        int64_t         x_nb1,
        float         * y0_data,
        int64_t         y0_nb1,
        float         * y1_data,
        int64_t         y1_nb1,
        int32_t         K,
        int32_t         M0,
        int32_t         M1,
        int32_t         T);

// Telemetry counter for automatic ggml-cuda fused router+latent_down dispatches.
GGML_BACKEND_API int64_t ggml_nano_fused_router_dispatch_count(void);
GGML_BACKEND_API void    ggml_nano_fused_router_reset_count(void);

#ifdef __cplusplus
} // extern "C"

static inline bool ggml_nano_env_toggle(const char * env_name) {
    const char * val = std::getenv(env_name);
    if (val != nullptr && val[0] != '\0') {
        return std::atoi(val) != 0;
    }
    return !ggml_defaults_legacy();
}

static inline bool ggml_nano_graph_handshake_enabled() {
    return ggml_nano_env_toggle("LLAMA_NANO_GRAPH_HANDSHAKE");
}

static inline bool ggml_nano_fused_router_enabled() {
    return ggml_nano_env_toggle("LLAMA_NANO_FUSED_ROUTER");
}
#endif
