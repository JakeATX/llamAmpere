#pragma once

#include "ai4_v3_encode.h"
#include "ggml-ait5v.h"

#include <cstddef>
#include <cstdint>
#include <vector>

// CPU + Ampere CUDA encoder for GGML_TYPE_AIT5V_U2_512 (type 132, 5.03125 bpw, 16x512 slabs)
// and GGML_TYPE_AIT4V_U2_512 (type 133, 4.03125 bpw, same coarse ring with 2-bit fine).
// Supports pure L2, diagonal curvature weighting, and exact left-to-right inter-512 full-H Block-LDLQ
// (U_512 = U_rot * U_bb^{-1}) with exact weighted FP16 row-scale refit.

// Build the exact [bi*512 x 512] inter-512 LDLQ feedback matrix U_512[0:c0, c0:c0+512] = U_rot[0:c0, c0:c0+512] * U_bb^{-1}.
bool ait5v_build_u512_panel(
        const ai4_v3_hess_plan * plan,
        int64_t bi, int64_t K,
        std::vector<float> & U_panel_out);

// Build every inter-512 panel once (panels_out[bi], entry 0 empty) for callers that encode one tensor in several row
// blocks; returns false (panels_out cleared) if the plan has no full-H factor.
bool ait5v_build_all_u512_panels(
        const ai4_v3_hess_plan * plan,
        int64_t K,
        std::vector<std::vector<float>> & panels_out);

// Compute normalized per-column diagonal curvature weights diag(S_512, bi) for block bi (mean 1.0).
// The diagonal is a separable search proxy. The final fit uses the entire conditional metric.
bool ait5v_compute_block_col_weights(
        const ai4_v3_hess_plan * plan,
        int64_t bi,
        float col_w_out[AIT5V_BLOCK_K]);

// Apply left-to-right inter-512 LDLQ feedback on CPU: Y_blk[r, c] += sum_{i < bi*512} E_all[r, i] * U_512[i, c].
void ait5v_apply_ldlq_feedback_cpu(
        const ai4_v3_hess_plan * plan,
        int64_t bi, int64_t M, int64_t K,
        const float * E_all,
        float * Y_blk,
        const std::vector<float> * U_panel_opt = nullptr);

float ait5v_initial_scale(const float * y, const float * col_w, float default_unit = AIT5V_DEFAULT_UNIT);

// Shared finalization for both beam implementations (f_bits = 3 -> AIT5V_U2_512, f_bits = 2 -> AIT4V_U2_512).
// The coarse ring is fixed, the fine planes and scale are refit together.
bool ait5v_finish_row(const float * y, const double * metric, float scale, const uint32_t * coarse,
                      uint32_t * fine, uint16_t & scale_bits, const float * raw, float * error, int f_bits = 3);

bool ait5v_cpu_encode_tensor_ex(
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes,
        int keep = 1024, int starts = 1,
        const std::vector<std::vector<float>> * u512_panels = nullptr);

bool ait4v_cpu_encode_tensor_ex(
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes,
        int keep = 1024, int starts = 1,
        const std::vector<std::vector<float>> * u512_panels = nullptr);

#ifdef GGML_USE_CUDA
int ait5v_cuda_encode_tensor_ex(
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms = nullptr,
        int keep = 1024, int starts = 1,
        const std::vector<std::vector<float>> * u512_panels = nullptr);

int ait4v_cuda_encode_tensor_ex(
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms = nullptr,
        int keep = 1024, int starts = 1,
        const std::vector<std::vector<float>> * u512_panels = nullptr);

// Release persistent per-device scratch caches (frees VRAM before in-process KL polish).
void ait5v_cuda_release_caches();
#endif
