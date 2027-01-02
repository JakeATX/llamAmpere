#pragma once

// Hybrid dual-engine interactive prefill for Mistral 5 NemoChonk Nano (128..16K prompt regime).
//
// Keeps VRAM-resident experts in-place inside the MoE cache banks (zero PCIe traffic, zero cache eviction)
// and partitions active RAM-resident experts using a load-time calibrated minimax split:
//   - Heaviest k RAM experts (by token-pair count): streamed over a multi-bank pinned PCIe DMA ring
//     overlapped with GPU Tensor Core grouped matmul via hardware backend events.
//   - Remaining lighter RAM experts: computed concurrently across all physical CPU cores using
//     runtime-dispatched SIMD kernels (AVX-512 VNNI / AVX2+FMA / scalar) and reduced into the layer output.
//
// Prompts at or above the crossover threshold (default 16,384 tokens) hand off seamlessly to existing
// B1 layer-major bulk prefill.
//
// Kill switches:
//   LLAMA_NANO_DUAL_PREFILL=0   (or LLAMA_DEFAULTS=legacy) disables completely
//   LLAMA_NANO_DUAL_PREFILL_MIN_TOKENS=<N>   (default 128)
//   LLAMA_NANO_DUAL_PREFILL_MAX_TOKENS=<N>   (default 16384; crossover to B1)
//   LLAMA_NANO_DUAL_PREFILL_MAX_UB=<N>       (default 2048; max ubatch rows while cache stays warm)
//   LLAMA_NANO_DUAL_PREFILL_RING_BANKS=<N>   (default 3; pinned DMA ring depth)
//   LLAMA_NANO_DUAL_PREFILL_BANK_EXP=<N>     (default 8; experts per staging bank batch)
//   LLAMA_NANO_DUAL_PREFILL_THREADS=<N>      (default 0 = auto all physical cores)

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-defaults.h"
#include "llama.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <vector>

struct llama_cparams;
struct llama_model;
class llama_moe_cache;

// Hardware-calibrated minimax cost parameters for partitioning active RAM experts between
// the multi-bank PCIe DMA -> GPU Tensor Core ring and the all-core CPU parallel engine.
struct llama_dual_pf_cost_params {
    double pcie_us_per_exp   = 140.0; // host->device pinned DMA time per expert (up + down)
    double gpu_tc_us_per_exp =  60.0; // GPU Tensor Core compute time per staged expert
    double vram_headstart_us =   0.0; // GPU compute window of in-place VRAM experts (DMA prefill overlap)
    double cpu_fixed_us_exp  =  35.0; // CPU per-expert weight streaming fixed overhead
    double cpu_us_per_pair   =   1.2; // CPU per-token-pair marginal compute slope
    int    ring_capacity     =  24;   // ring_banks * bank_experts in flight before wrap
    int    batch_experts     =   8;   // experts staged per ring bank
    int    min_stage_experts =   2;   // minimum k worth spinning up the PCIe DMA ring
};

struct llama_dual_pf_split_result {
    int    n_gpu_stage = 0;   // heaviest k RAM experts assigned to PCIe DMA ring -> GPU
    int    n_cpu_tail  = 0;   // remaining lightest (n_ram - k) RAM experts assigned to CPU
    double est_gpu_us  = 0.0;
    double est_cpu_us  = 0.0;
    double est_wall_us = 0.0;
};

// Pure two-point linear calibration fit separating per-expert CPU weight streaming overhead from
// per-token-pair compute cost across n_exp probe experts evaluated at c_lo < c_hi total pairs.
// Falls back cleanly to a pure per-pair slope when probe timing is flat or noisy.
static inline void llama_dual_pf_calibrate_cpu_linear(
        int    n_exp,
        int    c_lo,
        double t_lo_us,
        int    c_hi,
        double t_hi_us,
        double & out_fixed_us_per_exp,
        double & out_us_per_pair) {
    out_fixed_us_per_exp = 0.0;
    out_us_per_pair      = 1.0;
    if (n_exp <= 0 || c_hi <= 0 || t_hi_us <= 0.0) {
        return;
    }
    if (c_lo > 0 && c_hi > c_lo && t_lo_us > 0.0 && t_hi_us > t_lo_us) {
        const double slope = (t_hi_us - t_lo_us) / (double) (c_hi - c_lo);
        const double fixed = (t_lo_us - (double) c_lo * slope) / (double) n_exp;
        if (fixed >= 0.0) {
            out_fixed_us_per_exp = fixed;
            out_us_per_pair      = std::max(0.15, slope);
            return;
        }
    }
    out_fixed_us_per_exp = 0.0;
    out_us_per_pair      = std::max(0.15, t_hi_us / (double) c_hi);
}

// Deterministic O(n_ram) minimax partition solver:
// Given `desc_counts[0..n_ram-1]` sorted descending by token-pair count, selects k in [0..n_ram]
// minimizing max(T_gpu(k), T_cpu(n_ram - k)) where:
//   T_dma(k) = k * t_dma                                      if k <= ring_capacity
//            = max(H, ring_capacity * t_dma) + (k - R) * t_dma  if k > ring_capacity
//   T_gpu(k) = H                                              if k == 0
//            = max(H + k * t_tc, T_dma(k) + min(k, B) * t_tc) if k > 0
//   T_cpu(k) = (n_ram - k) * c_exp + (P_total - P_staged(k)) * c_pair
static inline llama_dual_pf_split_result llama_dual_pf_solve_minimax_split(
        const int32_t * desc_counts,
        int             n_ram,
        const llama_dual_pf_cost_params & cost) {
    llama_dual_pf_split_result res;
    res.n_cpu_tail = std::max(0, n_ram);
    if (!desc_counts || n_ram <= 0) {
        res.est_gpu_us  = std::max(0.0, cost.vram_headstart_us);
        res.est_wall_us = res.est_gpu_us;
        return res;
    }

    int64_t total_pairs = 0;
    for (int i = 0; i < n_ram; ++i) {
        total_pairs += std::max<int32_t>(0, desc_counts[i]);
    }
    if (total_pairs <= 0) {
        res.est_gpu_us  = std::max(0.0, cost.vram_headstart_us);
        res.est_wall_us = res.est_gpu_us;
        return res;
    }

    const double t_dma    = std::max(10.0, cost.pcie_us_per_exp);
    const double t_tc     = std::max(5.0,  cost.gpu_tc_us_per_exp);
    const double head_us  = std::max(0.0,  cost.vram_headstart_us);
    const double c_exp    = std::max(0.0,  cost.cpu_fixed_us_exp);
    const double c_pair   = std::max(0.15, cost.cpu_us_per_pair);
    const int    ring_cap = std::max(1,    cost.ring_capacity);
    const int    bat_exp  = std::max(1,    cost.batch_experts);
    const int    min_stg  = std::max(1,    cost.min_stage_experts);

    const double cpu_all = (double) n_ram * c_exp + (double) total_pairs * c_pair;
    int    best_k    = 0;
    double best_gpu  = head_us;
    double best_cpu  = cpu_all;
    double best_wall = std::max(best_gpu, best_cpu);

    int64_t staged_pairs = 0;
    for (int i = 0; i < n_ram; ++i) {
        staged_pairs += std::max<int32_t>(0, desc_counts[i]);
        const int k   = i + 1;
        const int rem = n_ram - k;

        const double dma_wall = (k <= ring_cap)
                ? ((double) k * t_dma)
                : (std::max(head_us, (double) ring_cap * t_dma) + (double) (k - ring_cap) * t_dma);
        const double tail_tc = (double) std::min(k, bat_exp) * t_tc;
        const double t_gpu   = std::max(head_us + (double) k * t_tc, dma_wall + tail_tc);
        const double t_cpu   = (double) rem * c_exp + (double) (total_pairs - staged_pairs) * c_pair;
        const double t_wall  = std::max(t_gpu, t_cpu);

        if (t_wall < best_wall) {
            best_wall = t_wall;
            best_k    = k;
            best_gpu  = t_gpu;
            best_cpu  = t_cpu;
        }
        if (t_gpu > t_cpu) {
            break; // T_gpu is non-decreasing and T_cpu is strictly decreasing
        }
    }

    if (best_k < min_stg) {
        best_k    = 0;
        best_gpu  = head_us;
        best_cpu  = cpu_all;
        best_wall = std::max(best_gpu, best_cpu);
    }

    res.n_gpu_stage = best_k;
    res.n_cpu_tail  = n_ram - best_k;
    res.est_gpu_us  = best_gpu;
    res.est_cpu_us  = best_cpu;
    res.est_wall_us = best_wall;
    return res;
}

// Per-expert task item used by the CPU parallel MoE matmul interface (compatible with Nano-1 SIMD kernels).
struct llama_dual_pf_cpu_expert_task {
    const void    * w_up       = nullptr; // pointer to single expert up weight [L, Fx]
    const void    * w_down     = nullptr; // pointer to single expert down weight [Fx, L]
    ggml_type       type_up    = GGML_TYPE_F32;
    ggml_type       type_down  = GGML_TYPE_F32;
    size_t          row_nb_up  = 0;       // bytes per row of w_up
    size_t          row_nb_dn  = 0;       // bytes per row of w_down
    const int32_t * pair_toks  = nullptr; // token indices [n_pairs]
    const float   * pair_wts   = nullptr; // routing weights [n_pairs]
    int32_t         n_pairs    = 0;
};

// Optional external CPU expert kernel hook (allows Nano-1 AVX-512/AVX2 kernels to register seamlessly).
// Return true if handled, false to fall back to the built-in runtime multi-ISA SIMD engine.
using llama_dual_pf_cpu_kernel_fn = bool (*)(
        const llama_dual_pf_cpu_expert_task & task,
        const float * latent, // [L, T] column-major (token t at latent + t * L)
        int64_t       L,
        int64_t       Fx,
        float         relu_clamp,
        float       * out_accum, // [L, T] add weighted down outputs into out_accum + t * L
        void        * user_data);

LLAMA_API void llama_dual_pf_register_cpu_kernel(llama_dual_pf_cpu_kernel_fn fn, void * user_data);

// Partition plan for a single bucket of a MoE layer (exposed for deterministic unit testing).
struct llama_dual_pf_bucket_plan {
    struct active_exp {
        int32_t local_id  = -1; // index within bucket tensor [0, n_exp_bucket)
        int32_t vram_slot = -1; // >= 0 if VRAM-resident, else -1
        int32_t n_pairs   = 0;
        int32_t pair_beg  = 0;  // slice in sorted_pair_* arrays
    };

    std::vector<active_exp> vram_exps;  // Partition A: VRAM-resident in-place
    std::vector<active_exp> stage_exps; // Partition B: heaviest k RAM experts -> PCIe DMA ring
    std::vector<active_exp> cpu_exps;   // Partition C: remaining lightest RAM experts -> CPU pool

    // Compact pair arrays grouped per expert (indices into logical (r, t) grid).
    std::vector<int32_t> pair_tok;
    std::vector<int32_t> pair_route; // flat route slot t * R + r in [0, R * T)
    std::vector<float>   pair_wt;
    std::vector<int32_t> pair_vram_slot;

    llama_dual_pf_split_result split;
};

// Pure deterministic partition planner (unit-tested directly):
// Classifies all routes hitting bucket `bucket_idx` into VRAM in-place (A), PCIe-staged GPU (B),
// and CPU parallel tail (C), sorting RAM experts descending by token-pair count before solving minimax.
LLAMA_API void llama_dual_pf_plan_bucket(
        const int32_t * ids,          // [R, T] logical expert ids (route r + t * R)
        const float   * weights,      // [R, T] routing weights
        int64_t         R,
        int64_t         T,
        int32_t         n_exp_bucket,
        const int32_t * logical_to_local, // [n_expert_total]: local id in [0, n_exp_bucket) or -1 (nullptr => identity)
        int32_t         n_expert_total,
        const int32_t * vram_slot_of_local, // [n_exp_bucket]: >= 0 if VRAM-resident else -1 (nullptr => all RAM)
        const llama_dual_pf_cost_params & cost,
        int             force_mode,   // 0=auto minimax, 1=force CPU all RAM, 2=force GPU stage all RAM
        llama_dual_pf_bucket_plan & out);

// CPU runtime SIMD ISA name selected by the built-in dual-prefill CPU engine.
LLAMA_API const char * llama_dual_pf_cpu_isa_name();

// Pure-CPU reference MoE evaluation (exact scalar/SIMD math) for deterministic parity verification.
LLAMA_API void llama_dual_pf_eval_cpu_tasks(
        const llama_dual_pf_cpu_expert_task * tasks,
        int                                   n_tasks,
        const float                         * latent,
        int64_t                               L,
        int64_t                               Fx,
        int64_t                               T,
        float                                 relu_clamp,
        float                               * out_routed, // zeroed by caller or overwritten? adds into zeroed [L, T]
        int                                   n_threads = 0);

class llama_moe_dual_prefill {
public:
    // Kill switch: default ON unless LLAMA_NANO_DUAL_PREFILL=0 or LLAMA_DEFAULTS=legacy.
    static bool enabled() {
        const char * e = std::getenv("LLAMA_NANO_DUAL_PREFILL");
        if (e && *e) {
            return std::atoi(e) != 0;
        }
        return !ggml_defaults_legacy();
    }

    static int64_t min_tokens() {
        const char * e = std::getenv("LLAMA_NANO_DUAL_PREFILL_MIN_TOKENS");
        const int64_t v = (e && *e) ? std::atoll(e) : 128;
        return std::max<int64_t>(32, v);
    }

    // Crossover threshold: prompts with n_tokens < max_tokens() use dual-engine interactive prefill;
    // prompts with n_tokens >= max_tokens() hand off cleanly to B1 layer-major bulk streaming
    // (empirically measured on RTX 3090: dual-prefill wins 1.5x-2.3x on 1.5K-4K, while single-pass
    // partial-suspend B1 wins at >= 4.6K where multi-chunk dual-prefill would re-stream RAM experts).
    static int64_t max_tokens() {
        const char * e = std::getenv("LLAMA_NANO_DUAL_PREFILL_MAX_TOKENS");
        const int64_t v = (e && *e) ? std::atoll(e) : 4608;
        return std::max<int64_t>(min_tokens(), v);
    }

    static uint32_t max_ubatch_cfg() {
        const char * e = std::getenv("LLAMA_NANO_DUAL_PREFILL_MAX_UB");
        const int64_t v = (e && *e) ? std::atoll(e) : 2048;
        return (uint32_t) std::clamp<int64_t>(v, 256, 4096);
    }

    static int ring_banks_cfg() {
        const char * e = std::getenv("LLAMA_NANO_DUAL_PREFILL_RING_BANKS");
        const int v = (e && *e) ? std::atoi(e) : 3;
        return std::clamp(v, 2, 6);
    }

    static int bank_experts_cfg() {
        const char * e = std::getenv("LLAMA_NANO_DUAL_PREFILL_BANK_EXP");
        const int v = (e && *e) ? std::atoi(e) : 8;
        return std::clamp(v, 2, 16);
    }

    // Effective B1 crossover threshold when dual-prefill is active:
    // Honors explicit LLAMA_NANO_B1_MIN_TOKENS if user set it; otherwise raises crossover to max_tokens() (16384).
    static int64_t b1_crossover_tokens(int64_t base_b1_min_tokens) {
        if (!enabled()) {
            return base_b1_min_tokens;
        }
        const char * b1_explicit = std::getenv("LLAMA_NANO_B1_MIN_TOKENS");
        if (b1_explicit && *b1_explicit) {
            return base_b1_min_tokens;
        }
        return std::max<int64_t>(base_b1_min_tokens, max_tokens());
    }

    static bool eligible_for_tier(bool ram_tier_active, bool nvme_tier_enabled) {
        return !ram_tier_active && !nvme_tier_enabled;
    }

    static bool eligible(const llama_model & model, const llama_cparams & cparams);

    llama_moe_dual_prefill(const llama_model & model, ggml_backend_t backend_gpu, const llama_moe_cache * moe_cache);
    ~llama_moe_dual_prefill();

    bool ok() const;
    void set_moe_cache(const llama_moe_cache * moe_cache);

    // Call-level routing predicate: true when a prompt of n_tokens_all belongs to the interactive regime
    // [min_tokens(), crossover) and should keep moe_cache warm instead of invoking B1 bulk streaming.
    bool should_handle_call(int64_t n_tokens_all) const;

    // Ubatch-level graph predicate: true when this ubatch should dispatch MoE layers through dual-prefill
    // (covers both main chunks >= min_tokens and non-trivial tail ubatches > 16 so sched never offloads a full layer).
    bool active_for_ubatch(int64_t ubatch_tokens, bool is_b1_slice, bool call_active) const;

    uint32_t max_ubatch_tokens() const;

    bool layer_supported(int il, int64_t n_tokens, int64_t n_expert_used) const;

    // Build a single compact graph node (GGML_OP_CUSTOM on backend_cpu) replacing the layer's routed MoE
    // chain with concurrent VRAM-in-place + PCIe DMA ring GPU + all-core CPU execution.
    // Returns F32 [L, T] routed output (weighted and reduced, ready for ffn_routed_norm).
    ggml_tensor * build_layer_node(
            ggml_context       * ctx0,
            ggml_cgraph        * gf,
            ggml_backend_sched_t sched,
            ggml_backend_t       backend_cpu,
            ggml_tensor        * latent,
            ggml_tensor        * selected_experts,
            ggml_tensor        * weights,
            int                  il);

    // Free transient VRAM staging banks / workspace (called before B1 bulk prefill suspends moe_cache).
    void release_vram();

    // Runtime telemetry counters (for logging / diagnostics).
    struct telemetry {
        uint64_t calls            = 0;
        uint64_t tokens           = 0;
        uint64_t vram_experts     = 0;
        uint64_t gpu_ring_experts = 0;
        uint64_t cpu_experts      = 0;
        double   pcie_gbps        = 0.0;
    };
    telemetry get_telemetry() const;

    // Deterministic test helper: runs a synthetic 3-way split (VRAM in-place + PCIe ring GPU + CPU tail)
    // on an explicit GPU backend (or CPU-emulated GPU when backend_gpu == nullptr) against provided tensors.
    static LLAMA_API bool execute_synthetic_split_for_test(
            ggml_backend_t        backend_gpu,
            const ggml_tensor   * w_up_host,
            const ggml_tensor   * w_down_host,
            const ggml_tensor   * bank_up_vram,    // optional VRAM cache bank (subset of experts)
            const ggml_tensor   * bank_down_vram,
            const int32_t       * vram_slot_of_exp, // [E]: slot in bank_*_vram or -1
            const float         * latent_host,     // [L, T]
            const int32_t       * ids_host,        // [R, T]
            const float         * weights_host,    // [R, T]
            int64_t               R,
            int64_t               T,
            float                 relu_clamp,
            const llama_dual_pf_cost_params & cost,
            int                   force_mode,      // 0=auto, 1=cpu, 2=gpu_ring
            float               * out_routed,      // [L, T]
            llama_dual_pf_split_result * out_split = nullptr);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
