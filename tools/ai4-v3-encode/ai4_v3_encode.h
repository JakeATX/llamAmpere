#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Unified Hardened Fast Encoder (v3 + Full/Intra-Block Hessian-LDLQ) for the locked zero-SMEM sm_86/sm_80 ladder:
//   - GGML_TYPE_AIT2_U2/512/U(2.025–2.125 bpw, H256/H128, L=16 1MAD C=0xC3CCD12D, ROLL=64)
//   - GGML_TYPE_AIF25_V3     (2.5625 bpw, type 155, SPAN=256, H256, 46-lvl IH3, ROLL=31)
//   - GGML_TYPE_AIF25_V3_128 (2.6250 bpw, type 156, SPAN=128, H128, 46-lvl IH3, ROLL=31)
//   - GGML_TYPE_AIF35_V3     (3.5625 bpw, type 157, SPAN=256, H256, 61-lvl IH4, ROLL=31)
//   - GGML_TYPE_AIF35_V3_128 (3.6250 bpw, type 158, SPAN=128, H128, 61-lvl IH4, ROLL=31)
//   - GGML_TYPE_AIT3_U2/512/U(3.025–3.125 bpw, H256/H128, L=16 1MAD C=0x87D8D12D, ROLL=64)
//   - GGML_TYPE_AIT4_U2/512/U(4.025–4.125 bpw, H256/H128, L=16 1MAD C=0xAA73876B, ROLL=64)
//   - GGML_TYPE_AIT5_U       (5.1250 bpw, type 114, H256/H128, L=16 1MAD C=0xAA73876B, ROLL=64)
//   - GGML_TYPE_AI65NL       (6.6250 bpw, type 131, H256/H128, Base-45 NL mirrored 1696 B, intra-128 pairwise LDLQ)

enum ai4_v3_ldlq_mode {
    AI4_V3_LDLQ_BLK128     = 0, // Exact inter-128 Block-LDLQ only (0 broken trellis boundaries)
    AI4_V3_LDLQ_MM_VITERBI = 1, // Inter-128 Block-LDLQ + intra-128 MM-Viterbi proximal polish on exact S_ch
    AI4_V3_LDLQ_SUBBLK16   = 2, // Inter-128 Block-LDLQ + intra-128 sub-block windowed Viterbi-LDLQ (blk_w=16)
    AI4_V3_LDLQ_SUBBLK32   = 3, // Inter-128 Block-LDLQ + intra-128 sub-block windowed Viterbi-LDLQ (blk_w=32)
    AI4_V3_LDLQ_AUTO       = 4, // Default: AIF25 SUBBLK16/MM; AITk preserves blk128 + MM-Viterbi unchanged
    AI4_V3_LDLQ_BLK8       = 5, // Explicit: inter-128 Block-LDLQ + intra-128 8-col tile-to-tile LDLQ for AITk
    AI4_V3_LDLQ_AUTO_BLK8  = 6, // Opt-in auto: AITk switches to BLK8 on outlier Hessians (max/med>500 or gain>1.5 dB), else MM
};

struct ai4_v3_encode_opts {
    bool              use_ldlq        = true;
    ai4_v3_ldlq_mode  ldlq_mode       = AI4_V3_LDLQ_AUTO;
    double            ldlq_damp       = 0.05;   // Relative trace damping (safer default against nullspace spikes)
    bool              auto_damp       = true;   // Step up damping cleanly if unweighted min_cos < cos_guard
    double            cos_guard       = 0.945;  // Unweighted slab min_cos guard for adaptive damping
    int               mm_iters        = 2;      // Intra-128 MM-Viterbi proximal iterations (strictly monotonic)
    bool              hess_scale      = true;   // Exact Hessian-weighted optimal scale & full-row polish
    int               refine_passes   = 2;      // Scale + Viterbi refinement passes per span (1 or 2)
    bool              use_pis         = false;
    bool              verify_cpu      = true;
    double            min_cos         = 0.93;
    int               n_threads       = 0;
};

struct ai4_v3_verify_stats {
    bool    ok        = false;
    double  sqnr_db   = 0.0;
    double  rel_rmse  = 0.0;
    double  min_cos   = 0.0;
    int64_t nan_count = 0;
    size_t  nbytes    = 0;
};

// Precomputed FP64 Hessian-LDLQ plan (supports BOTH full H = X^T X and zero-storage diagonal imatrix h_I).
struct ai4_v3_hess_plan {
    int64_t K            = 0;
    int     rb           = 256;
    int64_t blk_w        = 128;   // Always 128 so AIF25_V3 SPAN=256 splits into two 128-chunks!
    double  damp_used    = 0.05;
    bool    is_diag_only = false; // True when constructed from diagonal imatrix h_I
    bool    for_aif25    = false; // True when intra-128 sub-block G uses AIF25_V3 Viterbi pair permutation
    bool    for_aitk     = false; // True when type is AITk (enables intra-128 8-col tile-to-tile G_sub8)
    double  h_diag_max_over_med = 1.0; // Pre-rotation H_diag max / median ratio (outlier detector)

    // Outer inter-128 upper-unit block reverse Cholesky:
    // - Full H: U_rot [K * K] row-major FP32
    // - Diag-only (rb==256): U_rot empty; only G01_diag [(K/256) * 128 * 128] is non-zero!
    std::vector<float> U_rot;
    std::vector<float> G01_diag;

    // Per-128-chunk exact Schur complements S_ch [(K/128) * 128 * 128] in rotated column order
    std::vector<float> S_ch;
    std::vector<float> S_lam_max;          // [K/128] max eigenvalue of S_ch (for guaranteed MM-Viterbi descent)
    std::vector<float> intra_gain_db;      // [K/128] exact theoretical intra-128 sub-blk16 gain (dB)
    std::vector<float> intra_gain_blk8_db; // [K/128] exact theoretical intra-128 blk8 tile-LDLQ gain (dB)

    // Precomputed intra-128 sub-block reverse Cholesky feedback matrices [(K/128) * 128 * 128]
    std::vector<float> G_sub8;  // Rotated column order (for AITk 16x8 independent trellis tiles)
    std::vector<float> G_sub16;
    std::vector<float> G_sub32;

    // Precomputed intra-128 exact 2x2 pairwise reverse Cholesky for AI65NL (Sk = G_pair2 * S_2x2 * G_pair2^T):
    //   - G_pair2 [(K/128) * 128 * 128] FP32 (upper-block-triangular with 2x2 identity on diag)
    //   - D_pair2 [(K/128) * 128] FP32 (diagonal weights of the 64 2x2 Schur blocks)
    bool               for_ai65nl = false;
    std::vector<float> G_pair2;
    std::vector<float> D_pair2;

    // Rotated Hessian blocks for exact Hessian-weighted scale polish:
    // - H_rot_blk [(K/rb) * rb * rb] FP32 (always populated)
    // - H_rot_full [K * K] FP32 (populated when !is_diag_only, for full-row simultaneous scale polish)
    std::vector<float> H_rot_blk;
    std::vector<float> H_rot_full;
};

// Format string parser/formatter (accepts: ait2/3/4_u2[_512], ait2/3/4/5_u, aif25_v3[_128], aif35_v3[_128], ai65nl, q8_0, q6_k).
ggml_type ai4_v3_parse_type(const char * name);
bool      ai4_v3_is_v3_type(ggml_type type);
bool      ai4_v3_is_aitk_type(ggml_type type);
int       ai4_v3_aitk_k(ggml_type type);
int       ai4_v3_aitk_units(ggml_type type);
uint32_t  ai4_v3_aitk_mul(ggml_type type);
int       ai4_v3_rot_size(ggml_type type, int64_t K);
size_t    ai4_v3_tensor_nbytes(ggml_type type, int64_t M, int64_t K);

// Exact Hadamard rotation (sign-flip + normalized FWHT, rb = 128 or 256) on [M, K] row-major FP32.
void ai4_v3_rotate_matrix_cpu(const float * W, float * Y, int64_t M, int64_t K, int rb, const float * pis_inv = nullptr);
void ai4_v3_unrotate_matrix_cpu(const float * Y, float * W, int64_t M, int64_t K, int rb);

// Pre-Hadamard Fisher-balanced diagonal channel equilibration:
bool ai4_v3_compute_pis(
        const float * W, int64_t M, int64_t K,
        const float * h_I_diag, const float * h_O_diag,
        float * pis_out);

// Legacy compatibility wrapper: exact FP64 Block Reverse Cholesky U_rot [K, K].
bool ai4_v3_compute_ldlq_u_fp64(
        const double * H_orig, int64_t K, int rb, int64_t blk_w, double damp,
        const float * pis, float * U_rot_out);

// Build complete FP64 Hessian-LDLQ plan from FULL H_orig [K, K] (always outer blk_w = 128 + exact S_ch + G_sub16/32).
bool ai4_v3_build_hess_plan_fp64(
        const double * H_orig, int64_t K, int rb, ggml_type type, double damp,
        const float * pis, ai4_v3_hess_plan & plan_out);

// Build complete FP64 Hessian-LDLQ plan from DIAGONAL imatrix h_I [K] (ZERO KxK allocation, O(K*rb) fast!).
bool ai4_v3_build_hess_plan_diag_fp64(
        const double * h_I_diag, int64_t K, int rb, ggml_type type, double damp,
        const float * pis, ai4_v3_hess_plan & plan_out);

void ai4_v3_finalize_chunk_schur_cpu(
        int64_t bk, const double * Sk_f64, double lam_fallback,
        ai4_v3_hess_plan & plan);

// Returns true when AITk should use intra-128 8-column tile-to-tile LDLQ (explicit BLK8 or AUTO on outlier Hessian).
bool ai4_v3_plan_prefers_aitk_blk8(const ai4_v3_hess_plan * plan, const ai4_v3_encode_opts & opts);

// Exact Qwen 3.5 GDN V-head permutation (16, 3, 128) -> (3, 16, 128).
bool ai4_v3_permute_qwen35_gdn_f32(const char * tensor_name, const float * src, float * dst, int64_t M, int64_t K);

// Legacy pure-CPU encoder API (kept for compatibility).
bool ai4_v3_cpu_encode_tensor(
        ggml_type type,
        const float * W, int64_t M, int64_t K,
        const float * U_rot,
        const float * pis,
        uint8_t * dst, size_t dst_nbytes);

// Upgraded pure-CPU encoder supporting full/diag Hessian plan, intra-128 sub-block / MM-Viterbi, & Hessian scale polish.
bool ai4_v3_cpu_encode_tensor_ex(
        ggml_type type,
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes);

// CPU-only roundtrip dequantization & integrity verification through unified libggml.
ai4_v3_verify_stats ai4_v3_verify_dequant_cpu(
        ggml_type type,
        const float * W_ref,
        const uint8_t * encoded, size_t encoded_nbytes,
        int64_t M, int64_t K,
        double min_cos_thresh = 0.93,
        bool check_all_slabs = false);

#ifdef GGML_USE_CUDA
// GPU-accelerated FP64 Block Reverse Cholesky (uses cublasDgemm for 100x faster K=5120/17408 factorization).
bool ai4_v3_build_hess_plan_gpu_fp64(
        const double * H_orig, int64_t K, int rb, ggml_type type, double damp,
        const float * pis, ai4_v3_hess_plan & plan_out);

// Legacy CUDA encoder API.
int ai4_v3_cuda_encode_tensor(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const float * U_rot_host,
        const float * pis_host,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms = nullptr);

// Upgraded zero-spill Ampere (sm_80;sm_86) GPU encoder with full/diag Hessian plan, intra-128 sub-block / MM-Viterbi,
// and exact Hessian-weighted scale polish.
int ai4_v3_cuda_encode_tensor_ex(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms = nullptr);

// L2-flushed real-data GPU microbenchmark comparing all formats.
int ai4_v3_cuda_self_bench(int64_t M, int64_t K, int iters);
#endif
