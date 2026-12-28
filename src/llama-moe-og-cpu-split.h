#pragma once

// ONEGRAPH CPU-split host execution pool for MoE experts
// (MXFP4, AIF25_V3 / AIF25_V3_128, Q4_K, IQ4_XS; gate-less clamped ReLU^2 and gated SwiGLU).
// Controlled by GGML_MOE_CPU_SPLIT=1. Runs missed experts on a pinned spinning all-core SIMD CPU pool
// in parallel with GPU attention, GPU hit compute, and remaining PCIe copies inside ONEGRAPH with zero graph splits.

#include "ggml.h"
#include "ggml-moe-onegraph.h"

#include <cstdint>
#include <memory>
#include <vector>

struct llama_moe_og_cs_plan_item {
    int32_t expert = -1;
    int32_t count  = 0;
};

struct llama_moe_og_cs_job {
    uint64_t              seq      = 0;
    int32_t               layer    = -1;
    int32_t               n_exp    = 0;
    int32_t               n_route  = 0;
    int32_t               n_tokens = 0;
    int32_t               expert[GGML_MOE_OG_CS_MAX_EXPERTS] = {};
    int32_t               first[GGML_MOE_OG_CS_MAX_EXPERTS + 1] = {};
    int32_t               tok_of[GGML_MOE_OG_CS_MAX_ROUTES] = {};
    ggml_moe_og_cs_slot * slot     = nullptr;
};

class llama_moe_og_cpu_pool {
public:
    static bool enabled();
    static bool legacy_defaults();

    static std::vector<int> discover_pool_cpus_for_test(bool smt);
    // n_cpus: cpus the pool may use, after the host-core reserve; n_phys: physical cores before the reserve (0 = unknown),
    // read only by LLAMA_MOE_CPU_THREADS_CAP=1 (default 0), which caps the result to clamp(n_phys/2, 1, 16)
    static int default_pool_threads(size_t n_cpus, size_t n_phys = 0);

    llama_moe_og_cpu_pool();
    ~llama_moe_og_cpu_pool();

    // Register a cached gate-less ReLU^2 MoE layer (up + down: MXFP4, AIF25_V3/AIF25_V3_128, Q4_K, IQ4_XS).
    // Returns true if this layer can be executed on the host pool.
    bool register_layer(int32_t cache_il, const ggml_tensor * up, const ggml_tensor * down, float relu_clamp);

    // Register a cached MoE layer with optional gate tensor:
    //   gate == nullptr -> gate-less clamped ReLU^2 (up -> act -> down)
    //   gate != nullptr -> fused gated SwiGLU (gate + up -> silu(gate)*up -> down)
    bool register_layer(int32_t cache_il, const ggml_tensor * gate, const ggml_tensor * up,
                        const ggml_tensor * down, float relu_clamp);

    // Start the pinned worker threads and run startup calibration probes on registered layers.
    bool start_and_probe(bool early_demand);

    bool is_running() const;
    bool layer_ok(int32_t cache_il) const;
    int  num_threads() const;
    int  min_misses() const;

    // Partition missed experts of a lookup into CPU-computed vs GPU-uploaded.
    // `misses` contains distinct missed experts and their route counts in this lookup.
    // Populates `cpu_experts` with the subset assigned to the CPU (order: fewest routes first).
    void plan_split(int32_t cache_il, const std::vector<llama_moe_og_cs_plan_item> & misses,
                    std::vector<int32_t> & cpu_experts);

    // Enqueue a CPU-split job onto the lock-free SPSC ring (called by ONEGRAPH worker thread).
    // Non-blocking: wakes the pinned pool and returns immediately.
    void submit(const llama_moe_og_cs_job & job);

    // Drain any in-flight CPU jobs (called on quiesce / teardown).
    void drain();

    // Sparse ReLU^2 down telemetry: plane views built, route chunks run sparse / dense on an expert with a view.
    void sparse_down_stats(uint64_t & views, uint64_t & sparse_chunks, uint64_t & dense_chunks) const;

    // Log final host + GPU join telemetry summary.
    void log_summary(const ggml_moe_og_cs_ring * cs_ring) const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
