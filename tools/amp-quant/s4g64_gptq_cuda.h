#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <vector>

struct s4g64_quant_opts {
    bool   allow_neg8           = true;   // true: [-8, 7], false: [-7, 7]
    bool   enable_gptq          = true;   // true: full-Hessian GPTQ/LDLQ, false: MSE-RTN
    bool   intra_gptq           = true;   // intra-64 column Cholesky error compensation
    bool   use_nvfp4            = false;  // false: S4G64 (4.25 bpw), true: NVFP4 + scalar .scale
    bool   cpu_only             = false;
    double damp                 = 0.01;   // relative trace damping (Opus §3.4: 0.01 * mean(diag))
    float  tensor_scale_override = 0.0f;  // >0 forces scalar tensor multiplier
};

struct s4g64_quant_stats {
    bool    ok                   = false;
    float   tensor_scale         = 1.0f;
    double  damp_used            = 0.0;
    double  h_diag_max_over_med  = 1.0;
    double  cos_sim              = 1.0;
    double  rel_w_rmse           = 0.0;
    double  weighted_rel_err     = 0.0;
    int64_t n_subnormals         = 0;
    int64_t nan_count            = 0;
    int64_t n_neg8_used          = 0;
};

struct s4g64_hess_plan {
    uint64_t plan_id            = 0;
    int64_t K                   = 0;
    bool    is_nvfp4            = false;
    double  damp_used           = 0.0;
    double  h_diag_max_over_med = 1.0;

    // Inter-64 upper unit-triangular reverse Cholesky factor [K * K] row-major FP32 (H = U_rot * S_diag * U_rot^T)
    std::vector<float> U_rot;
    // Per-64-block intra-block LDLQ factors [(K/64) * 64 * 64] & [(K/64) * 64]
    std::vector<float> U_sub64;
    std::vector<float> D_sub64;
};

// Build exact FP64 64-col block Schur + intra-64 reverse Cholesky plan from symmetric H_orig [K, K].
// If !is_nvfp4, rotates H_orig on both sides by S4G64's D*H64 before factoring.
bool s4g64_build_hess_plan(
        const double *          H_orig,
        int64_t                 K,
        bool                    is_nvfp4,
        double                  damp_init,
        bool                    cpu_only,
        s4g64_hess_plan &       plan_out);

// Encode one [M, K] row-major FP32 matrix into S4G64 (16-row slabs) or NVFP4 (row-wise block_nvfp4).
// When use_nvfp4 == true, stats_out->tensor_scale holds scale_2 to store in <tensor>.scale (F32 {1}).
bool s4g64_encode_matrix(
        const float *           W_f32,
        int64_t                 M,
        int64_t                 K,
        const s4g64_hess_plan * plan_opt,
        const double *          H_orig_opt,
        const s4g64_quant_opts & opts,
        uint8_t *               dst_bytes,
        size_t                  dst_nbytes,
        s4g64_quant_stats *     stats_out);

// Dequantize S4G64 or NVFP4 back to [M, K] row-major FP32 on CPU for roundtrip verification.
bool s4g64_verify_dequant_cpu(
        const float *           W_ref,
        const uint8_t *         q_bytes,
        int64_t                 M,
        int64_t                 K,
        bool                    is_nvfp4,
        float                   tensor_scale,
        const double *          H_orig_opt,
        s4g64_quant_stats *     stats_out);

// Explicitly release persistent CUDA workspace buffers / cuBLAS handle before process exit.
void s4g64_release_cuda_cache(void);
