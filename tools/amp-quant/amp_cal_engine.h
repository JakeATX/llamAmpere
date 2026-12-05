#pragma once

#include "amp_cal_format.h"

#include <cstdint>
#include <string>
#include <vector>

namespace amp {

struct AmpCalOptions {
    std::string model_path;
    std::string out_path;
    std::string calib_text_path;     // Empty -> use built-in multi-domain calibration corpus
    int64_t     n_tokens        = 32768; // Total calibration tokens (default 32K = 64 x 512)
    int32_t     chunk_size      = 512;   // Tokens per forward chunk
    int32_t     n_gpu_layers    = -1;    // -1 = auto-fit leaving >= 2.5 GiB VRAM headroom
    int32_t     n_threads       = 0;     // 0 = auto CPU threads
    bool        cpu_only        = false; // Force pure CPU (zero CUDA init)
    bool        compact_cal     = false; // Store diagonal-only Hessians (tiny disk footprint)
    int64_t     max_full_k      = 32768; // Max K for dense full H (above falls back to diag)
    int64_t     moe_small_k_cap = 1024;  // Max K for per-expert full H in MoE MUL_MAT_ID
    double      max_acc_ram_gib = 0.0;   // Host RAM budget for Pass 1 accumulators (0 = auto 50% avail RAM, [4, 32] GiB)
    bool        run_probe       = true;  // Run fast forward-only single-tensor KLD sensitivity probe
    int64_t     probe_tokens    = 2048;  // Probe sequence tokens (e.g. 8 x 256)
    int32_t     probe_chunk     = 256;   // Tokens per probe chunk
    int32_t     probe_stride    = 4;     // Score every N-th position in probe
    double      probe_rel_mse   = 0.015; // Reference noise level (~3.5-bit) for sensitivity probe
    int32_t     probe_max_count = 0;     // 0 = probe all eligible tensors; >0 = stride-sample and interpolate
    bool        verbose         = false;
};

struct AmpCalSummary {
    bool        ok              = false;
    std::string arch;
    uint64_t    tokens_processed = 0;
    uint32_t    n_tensors       = 0;
    uint32_t    n_hess_groups   = 0;
    uint32_t    n_pis_groups    = 0;
    uint32_t    n_swiglu_trips  = 0;
    uint32_t    n_head_folds    = 0;
    uint32_t    n_probes        = 0;
    double      elapsed_sec     = 0.0;
    std::string error_msg;
};

// Runs full native C++/CUDA calibration + graph discovery + optional forward sensitivity probing,
// writing an atomic indexed `.ampcal` file to `opts.out_path`.
AmpCalSummary amp_run_calibration(const AmpCalOptions & opts);

// Estimate safe GPU layer offload count across all visible GPUs (leaving >= 2.5 GiB headroom per GPU).
int32_t amp_estimate_auto_ngl(const std::string & model_path, uint64_t model_file_size, bool cpu_only);

// Gather an arbitrarily strided/permuted F32 tensor [K=ne0, ne1, ne2, ne3] with byte strides nb[0..3]
// into a contiguous row-major [ne1 * ne2 * ne3, K] float buffer for exact SYRK accumulation.
bool amp_cal_gather_strided_f32(
        const char * src_bytes,
        size_t src_nbytes,
        int64_t K,
        int64_t ne1,
        int64_t ne2,
        int64_t ne3,
        size_t nb0,
        size_t nb1,
        size_t nb2,
        size_t nb3,
        std::vector<float> & out_contig);

} // namespace amp
