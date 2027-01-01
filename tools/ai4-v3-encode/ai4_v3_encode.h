#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Unified Fast Encoder (v3 + Full/Intra-Block Hessian-LDLQ) for the sm_86/sm_80 format ladder:
// - GGML_TYPE_AIT2_U2/512/U(2.025–2.125 bpw, H256/H128, L=16 1MAD C=0xC3CCD12D, ROLL=64)
// - GGML_TYPE_AIF25_V3     (2.5625 bpw, type 155, SPAN=256, H256, 46-lvl IH3, ROLL=31)
// - GGML_TYPE_AIF25_V3_128 (2.6250 bpw, type 156, SPAN=128, H128, 46-lvl IH3, ROLL=31)
// - GGML_TYPE_AIF35_V3     (3.5625 bpw, type 157, SPAN=256, H256, 61-lvl IH4, ROLL=31)
// - GGML_TYPE_AIF35_V3_128 (3.6250 bpw, type 158, SPAN=128, H128, 61-lvl IH4, ROLL=31)
// - GGML_TYPE_AIT3_U2/512/U(3.025–3.125 bpw, H256/H128, L=16 1MAD C=0x87D8D12D, ROLL=64)
// - GGML_TYPE_AIT4_U2/512/U(4.025–4.125 bpw, H256/H128, L=16 1MAD C=0xAA73876B, ROLL=64)
// - GGML_TYPE_AIT5_U       (5.1250 bpw, type 114, H256/H128, L=16 1MAD C=0xAA73876B, ROLL=64)
// - GGML_TYPE_AI65NL       (6.6250 bpw, type 131, H256/H128, Base-45 NL mirrored 1696 B, intra-128 pairwise LDLQ)

enum ai4_v3_ldlq_mode {
    AI4_V3_LDLQ_BLK128     = 0, // Exact inter-128 Block-LDLQ only (0 broken trellis boundaries)
    AI4_V3_LDLQ_MM_VITERBI = 1, // Inter-128 Block-LDLQ + intra-128 MM-Viterbi proximal polish on exact S_ch
    AI4_V3_LDLQ_SUBBLK16   = 2, // Inter-128 Block-LDLQ + intra-128 sub-block windowed Viterbi-LDLQ (blk_w=16)
    AI4_V3_LDLQ_SUBBLK32   = 3, // Inter-128 Block-LDLQ + intra-128 sub-block windowed Viterbi-LDLQ (blk_w=32)
    AI4_V3_LDLQ_AUTO       = 4, // Default struct mode: AIF25 SUBBLK16/MM; AITk blk128 + MM-Viterbi (CLI balanced/hq defaults select AUTO_BLK8)
    AI4_V3_LDLQ_BLK8       = 5, // Explicit: inter-128 Block-LDLQ + intra-128 8-col tile-to-tile LDLQ for AITk
    AI4_V3_LDLQ_AUTO_BLK8  = 6, // Standard CLI auto: AITk switches to BLK8 on outlier Hessians (max/med>500 or gain>1.5 dB), else MM
    AI4_V3_LDLQ_SUBBLK8    = 7, // Inter-128 Block-LDLQ + intra-128 8-col (4-pair) windowed Viterbi-LDLQ for AIF25/AIF35 (cross-tile8 coupling)
};

// Unified driver-policy contract (ai4_v3_encode_opts):
// - Damping policy: caller builds the Hessian plan with initial damp = max(damp_floor, base_init_damp),
//   where base_init_damp is 0.025 (H_diag max/med <= 500) or 0.05 (otherwise), raised for rare MoE experts
//   when evidence counts are available; damp_floor defaults to 0.025 (opt-in --damp-floor for A/B gating).
//   The encode entry points do NOT read ldlq_damp / auto_damp / cos_guard / use_pis / verify_cpu / verify_all_slabs / min_cos.
// - Verify policy: verify_cpu=true and verify_all_slabs=true by default (audit every slab; callers with
//   diagonal Hessian pass h_diag into ai4_v3_verify_dequant_cpu with tiny_row_norm_eps=1e-7 and unwt_cos_floor=0.90).
// - Approximate speed knobs (mm_reuse_seam, sub16_lookahead) default to exact/lossless values (false, 16).
struct ai4_v3_encode_opts {
    bool              use_ldlq        = true;
    ai4_v3_ldlq_mode  ldlq_mode       = AI4_V3_LDLQ_AUTO;
    double            ldlq_damp       = 0.05;   // driver policy: initial relative trace damping for the caller's plan build
    bool              auto_damp       = true;   // driver policy: step up damping if min_cos < cos_guard
    double            cos_guard       = 0.945;  // driver policy: slab min_cos guard for adaptive damping
    int               mm_iters        = 2;      // Intra-128 MM-Viterbi proximal iterations (strictly monotonic)
    bool              mm_on_subblk    = false;  // Opt-in: run exact-S_ch MM-Viterbi polish on sub8/sub16/sub32 chunks too (strict accept-if-better)
    bool              mm_reuse_seam   = false;  // Opt-in: reuse initial seam state in MM-Viterbi (guarded by strict accept-if-better)
    int               sub16_lookahead = 16;     // Opt-in: lookahead pair count for sub8/sub16/sub32 windowed Viterbi-LDLQ (default 16 = exact)
    bool              hess_scale      = true;   // Exact Hessian-weighted optimal scale & full-row polish
    int               refine_passes   = 2;      // Scale + Viterbi refinement passes per span (1 or 2)
    bool              use_psp         = true;   // Full-tile Per-Survivor Processing (per-survivor intra-8 causal prefix carry in AITk Viterbi)
    int               aitk_cta_cap    = 0;      // AITk GPU Viterbi CTAs in flight (0 = auto, see ai4_v3_aitk_cta_cap); output does not depend on it
    bool              use_pis         = false;  // driver policy (see above)
    bool              verify_cpu      = true;   // driver policy (see above)
    bool              verify_all_slabs = true;  // driver policy: audit all slabs by default (unified across tools)
    double            min_cos         = 0.93;   // driver policy (see above)
    bool              live_only_ridge = false;  // plan-build policy: apply damping ridge on live columns only (requires dead_col_mask)
    const uint8_t *   dead_col_mask   = nullptr;// optional [K] mask (1 = verified exact-zero reference column)
    float             sink_cap        = 0.0f;   // optional bounded nullspace error-sinking cap |Delta_{r,c}| <= sink_cap * rms(W_r) (0 = off)
    int64_t           sink_n_obs      = 0;      // observed calibration token count for this expert/slice
    int64_t           sink_min_obs    = 256;    // minimum observations before dead-column error sinking is allowed
    float             dead_row_eps    = 1e-6f;  // dead-row threshold for non-AITk row_w masking
    uint64_t *        sink_count_out  = nullptr;// optional telemetry counter for sunk dead columns
    int               n_threads       = 0;
    const float *     row_w           = nullptr; // Optional [M] per-row output importance weights (diag(H_out) for MoE / 2D diag-A)
    int64_t           row_w_len       = 0;       // Safety length check (must equal M when row_w != nullptr)
};

struct ai4_v3_verify_stats {
    bool    ok                   = false;
    double  sqnr_db              = 0.0;
    double  rel_rmse             = 0.0;
    double  min_cos              = 0.0;
    int64_t nan_count            = 0;
    size_t  nbytes               = 0;
    double  w_sqnr_db            = 0.0;
    double  w_rel_rmse           = 0.0;
    double  w_min_cos            = 1.0;
    bool    used_weighted_verify = false;
    // Diagnostics for a failed verify (V3 slab path): the row with the lowest unweighted / weighted cosine, its cosine,
    // its norm relative to the median non-tiny row norm, and the first check that failed (static string, never null).
    int64_t     worst_row          = -1;
    double      worst_row_cos      = 1.0;
    int64_t     worst_wrow         = -1;
    double      worst_wrow_cos     = 1.0;
    double      worst_row_rel_norm = 0.0;
    const char * fail_reason       = "none";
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
    std::vector<double> S_512; // Conditional metrics before eliminating each group of four chunks (AIT5V only).
    std::vector<float> S_lam_max;          // [K/128] max eigenvalue of S_ch (for guaranteed MM-Viterbi descent)
    std::vector<float> intra_gain_db;      // [K/128] exact theoretical intra-128 sub-blk16 gain (dB)
    std::vector<float> intra_gain_blk8_db; // [K/128] exact theoretical intra-128 blk8 tile-LDLQ gain (dB)

    // Precomputed intra-128 sub-block reverse Cholesky feedback matrices [(K/128) * 128 * 128]
    std::vector<float> G_sub8;  // Rotated column order (for AITk 16x8 independent trellis tiles)
    std::vector<float> G_sub16;
    std::vector<float> G_sub32;

    // Precomputed per-tile (8-col) exact reverse Cholesky for full-tile Per-Survivor Processing (PSP) on AITk & AIF25_V3:
    // - U_tile8 / D_tile8: factored from unconditioned Sk[ct*8..+8] for independent-tile modes (blk128 / AUTO).
    // - U_tile8_blk8 / D_tile8_blk8: factored from Schur-conditioned S_ct^{cond} inside G_sub8 (AITk blk8) or G_sub16 (AIF25 subblk16).
    std::vector<float> U_tile8;      // [(K/128) * 16 * 8 * 8] FP32
    std::vector<float> D_tile8;      // [(K/128) * 16 * 8] FP32
    std::vector<float> U_tile8_blk8; // [(K/128) * 16 * 8 * 8] FP32
    std::vector<float> D_tile8_blk8; // [(K/128) * 16 * 8] FP32
    std::vector<float> U_tile8_sub8; // [(K/128) * 16 * 8 * 8] FP32 (AIF25 SUBBLK8 conditioned PSP, coexists with U_tile8_blk8)
    std::vector<float> D_tile8_sub8; // [(K/128) * 16 * 8] FP32

    // Precomputed intra-128 exact 2x2 pairwise reverse Cholesky for AI65NL (Sk = G_pair2 * S_2x2 * G_pair2^T):
    // - G_pair2 [(K/128) * 128 * 128] FP32 (upper-block-triangular with 2x2 identity on diag)
    // - D_pair2 [(K/128) * 128] FP32 (diagonal weights of the 64 2x2 Schur blocks)
    bool               for_ai65nl = false;
    std::vector<float> G_pair2;
    std::vector<float> D_pair2;

    // Precomputed intra-128 exact 1x1 scalar reverse Cholesky for AI8H (Sk = G_scalar1 * diag(D_scalar1) * G_scalar1^T):
    // - G_scalar1 [(K/128) * 128 * 128] FP32 (upper unit triangular)
    // - D_scalar1 [(K/128) * 128] FP32 (Schur diagonal weights for weighted sub-scale search)
    bool               for_ai8h = false;
    std::vector<float> G_scalar1;
    std::vector<float> D_scalar1;
};

#ifdef AI4_V3_TEST
void ai4_v3_test_aif25_reference(const float * y, float scale, const ai4_v3_hess_plan & plan, uint32_t * words, float * q);
#endif

// Output-space row Hessian plan for Two-Sided Wavefront LDLQ (YAQA Kronecker Fisher).
// Factorizes damped H_O [M, M] = U_O * S_O * U_O^T where U_O is upper block-unit-triangular at block size br (multiple of 16).
struct ai4_v3_row_hess_plan {
    int64_t            M         = 0;
    int64_t            br        = 128; // Row block size (multiple of 16)
    double             damp_used = 0.05;
    std::vector<float> U_O;             // [M * M] row-major FP32 upper block-unit-triangular
    // Diagonal of the conditional within-block metric S_O (the Schur complement left for each row block once the
    // later blocks are eliminated; block 0 included), damped exactly like U_O. U_O alone cannot tell rows apart
    // inside a block (diag(100, 1) and diag(1, 1) both give U_O = I), so the AITk row weights come from here.
    std::vector<float> S_O_diag;        // [M]
    // Dense conditional blocks S_O, recorded after any retry ridge: block b (rows b*br ..) is row-major [nr_b, nr_b]
    // at offset b*br*br (only the last block can be short). The encoder keeps only their diagonals (row weights), so
    // the off-diagonal mass here is what a block size discards.
    std::vector<float> S_O;
};

// Per-row AITk weights from a row plan's S_O_diag: mean-normalized, clamped to [1e-3, 1000] x mean and renormalized,
// the same normalization as the diagonal-A path. Returns false (w cleared) when the plan has no usable diagonal.
bool ai4_v3_row_plan_row_weights(const ai4_v3_row_hess_plan & plan, std::vector<float> & w);

// Format string parser/formatter (accepts: ait2/3/4_u2[_512], ait2/3/4/5_u, aif25_v3[_128], aif35_v3[_128], ai65nl, ai8h, q8_0, q6_k).
ggml_type ai4_v3_parse_type(const char * name);
bool      ai4_v3_is_v3_type(ggml_type type);
bool      ai4_v3_is_aitk_type(ggml_type type);
// Single source of truth: true when positive diagonal row_w genuinely alters active-row quantization
// (i.e. 16 rows share a slab scale). Independent per-row-scale formats (AIF25_V3/AIF35_V3/AIT4V/AIT5V/AI65NL/AI8H)
// are mathematically scale-invariant to positive row_w[r] > 0; they benefit from full two-sided U_O row plans
// (including v5 MoE shared full A) and use row_w only for dead-row masking.
bool      ai4_v3_supports_row_w(ggml_type type);
// Single source of truth: true when the format's encoder implements bounded dead-column nullspace error sinking.
// Vernier entry points fail closed when opts.sink_cap > 0 on an unsupported type (dead_col_mask alone is valid for live_only_ridge).
bool      ai4_v3_format_supports_sink(enum ggml_type type);
inline bool ai4_v3_row_w_is_scale_coupled(ggml_type type) {
    return ai4_v3_supports_row_w(type);
}
inline bool ai4_v3_is_aitk_decode_type(ggml_type type) {
    return ai4_v3_is_aitk_type(type) || type == GGML_TYPE_AIT2P_U;
}
inline bool ai4_v3_is_slab16_decode_type(ggml_type type) {
    return ai4_v3_is_v3_type(type) || type == GGML_TYPE_AIT2P_U;
}
int       ai4_v3_aitk_k(ggml_type type);
int       ai4_v3_aitk_units(ggml_type type);
uint32_t  ai4_v3_aitk_mul(ggml_type type);
// CTAs in flight for the AITk GPU Viterbi. requested > 0 wins; else AI4_V3_AITK_CTA_CAP, else AI4_V3_AIT2_CTA_CAP (k=2 only),
// else a per-k default: 256 for k=2, 164 for k=3, one CTA per SM for k=4/5 (AIT4 on RTX 3090: 82 CTAs 39.7 s vs 41 73.4 s
// vs 256 48.0 s per 133M-param tensor, same output). Clamped to [1, 1024].
int       ai4_v3_aitk_cta_cap(int kbits, int sm_count, int requested);
int       ai4_v3_rot_size(ggml_type type, int64_t K);
size_t    ai4_v3_tensor_nbytes(ggml_type type, int64_t M, int64_t K);

// Clean-room conservative dead-neuron mask builder for ReLU^2 MoE experts.
// Never masks any column unless n_obs >= min_obs AND H_down_diag[c] == 0.0 (strictly dead on calibration).
// If W_up is provided, optionally requires ||W_up[c,:]||_2 < tau_w * median(||W_up||_2) when tau_w > 0.
size_t ai4_v3_build_dead_neuron_mask(
        const float * W_up, int64_t M_up, int64_t K_up,
        const double * H_down_diag, int64_t K_down,
        int64_t n_obs, int64_t min_obs,
        std::vector<uint8_t> & mask_out,
        double tau_w = 0.0);

// Clean-room single orthogonal projection step for bounded dead-column nullspace error sinking:
// Given rotated target y_orig [rb], current quantized rotated vector q_cur [rb], and dead pre-rotation
// column mask dead_col [rb], projects residual (q_cur - y_orig) back via R^T onto dead columns ONLY,
// clamps each Delta_j to [-abs_cap, +abs_cap], and returns y_new = y_orig + Delta_D * R_D^T.
// Guarantees zero change on active columns and exact 0.0 calibration output drift when x_D == 0.
bool ai4_v3_nullspace_sink_step_cpu(
        const float * y_orig,
        const float * q_cur,
        int rb,
        const uint8_t * dead_col,
        float abs_cap,
        float * y_new_out,
        float * delta_out = nullptr);

// Exact Hadamard rotation (sign-flip + normalized FWHT, rb = 128 or 256) on [M, K] row-major FP32.
void ai4_v3_rotate_matrix_cpu(const float * W, float * Y, int64_t M, int64_t K, int rb, const float * pis_inv = nullptr);
void ai4_v3_unrotate_matrix_cpu(const float * Y, float * W, int64_t M, int64_t K, int rb);

// Pre-Hadamard Fisher-balanced diagonal channel equilibration:
bool ai4_v3_compute_pis(
        const float * W, int64_t M, int64_t K,
        const float * h_I_diag, const float * h_O_diag,
        float * pis_out);

// Reference for input damping in the folded, pre-Walsh basis. Returns a negative value on invalid input.
double ai4_v3_input_damp_reference(const double * diag, int64_t n, int64_t stride, bool bound, double * max_over_med = nullptr);

// Legacy compatibility wrapper: exact FP64 Block Reverse Cholesky U_rot [K, K].
bool ai4_v3_compute_ldlq_u_fp64(
        const double * H_orig, int64_t K, int rb, int64_t blk_w, double damp,
        const float * pis, float * U_rot_out);

// Build complete FP64 Hessian-LDLQ plan from FULL H_orig [K, K] (always outer blk_w = 128 + exact S_ch + G_sub16/32).
bool ai4_v3_build_hess_plan_fp64(
        const double * H_orig, int64_t K, int rb, ggml_type type, double damp,
        const float * pis, ai4_v3_hess_plan & plan_out);

// Build complete FP64 Hessian-LDLQ plan from DIAGONAL imatrix h_I [K] (ZERO KxK allocation, O(K*rb) fast!).
// When live_only_ridge is true and dead_col_mask [K] is provided, damping ridge lambda is added to live columns only.
bool ai4_v3_build_hess_plan_diag_fp64(
        const double * h_I_diag, int64_t K, int rb, ggml_type type, double damp,
        const float * pis, ai4_v3_hess_plan & plan_out,
        const uint8_t * dead_col_mask = nullptr,
        bool live_only_ridge = false);

// General deterministic SPD 128x128 max-eigenvalue estimator (safe for Walsh-diagonalizable and full-H matrices).
double ai4_v3_max_eig_spd_128_cpu(const double * S);

// Build FP64 Block Reverse Cholesky row plan from output Fisher H_O [M, M] (for Two-Sided Wavefront LDLQ).
bool ai4_v3_build_row_hess_plan_fp64(
        const double * H_O_orig, int64_t M, int64_t br, double damp_out,
        ai4_v3_row_hess_plan & plan_out);

// Compute exact two-sided quadratic error ratio tr(E^T H_O E H_I) / tr(W^T H_O W H_I) on CPU.
double ai4_v3_eval_twosided_werr_cpu(
        const float * W, const float * W_hat,
        const double * H_I, const double * H_O,
        int64_t M, int64_t K);

void ai4_v3_finalize_chunk_schur_cpu(
        int64_t bk, const double * Sk_f64, double lam_fallback,
        ai4_v3_hess_plan & plan);

// Checked variant: returns false if any intra-128 sub-block Cholesky fails even after retry with lam_fallback.
bool ai4_v3_finalize_chunk_schur_checked_cpu(
        int64_t bk, const double * Sk_f64, double lam_fallback,
        ai4_v3_hess_plan & plan,
        double lam_max_override = -1.0);

// Compute exact conditional FP16 span scale minimizing J(d) = d^2 <Q_eff,Q_eff>_S - 2*d <Q_eff,Y_eff>_S
// over exact d* and +-2 FP16 ULPs (with Q_eff = Q(I+N), Y_eff = Y0 + WN). Returns optimal FP16 code.
uint16_t ai4_v3_conditional_refit_fp16_row(
        const float * Q_eff_row,
        const float * Y_eff_row,
        const float * S_ch_base,
        int sc_n,
        uint16_t cur_du_fallback,
        double * out_best_j);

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

// Two-Sided Wavefront LDLQ CPU encoder (when row_plan == nullptr, bit-identical to ai4_v3_cpu_encode_tensor_ex).
bool ai4_v3_cpu_encode_tensor_twosided(
        ggml_type type,
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * col_plan,
        const ai4_v3_row_hess_plan * row_plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes);

// CPU-only roundtrip dequantization & integrity verification through unified libggml.
// When h_diag [K] is supplied, checks h-weighted cosine against min_cos_thresh alongside unweighted unwt_cos_floor.
// tiny_row_norm_eps aligns asymmetric-zero tolerance with encode_v3_driver.py (default 1e-7) so legitimately underflowing
// tiny reference rows do not false-trip while dropped live rows and nonzero-on-exact-zero rows still fail.
ai4_v3_verify_stats ai4_v3_verify_dequant_cpu(
        ggml_type type,
        const float * W_ref,
        const uint8_t * encoded, size_t encoded_nbytes,
        int64_t M, int64_t K,
        double min_cos_thresh = 0.93,
        bool check_all_slabs = false,
        const double * h_diag = nullptr,
        double tiny_row_norm_eps = 1e-7,
        double unwt_cos_floor = 0.90);

#ifdef GGML_USE_CUDA
// GPU-accelerated FP64 Block Reverse Cholesky (uses cublasDgemm for 100x faster K=5120/17408 factorization).
bool ai4_v3_build_hess_plan_gpu_fp64(
        const double * H_orig, int64_t K, int rb, ggml_type type, double damp,
        const float * pis, ai4_v3_hess_plan & plan_out);

// GPU-accelerated FP64 Block Reverse Cholesky for output-space row Fisher H_O [M, M].
bool ai4_v3_build_row_hess_plan_gpu_fp64(
        const double * H_O_orig, int64_t M, int64_t br, double damp_out,
        ai4_v3_row_hess_plan & plan_out);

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

// Two-Sided Wavefront LDLQ GPU encoder (when row_plan == nullptr, bit-identical to ai4_v3_cuda_encode_tensor_ex).
int ai4_v3_cuda_encode_tensor_twosided(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * col_plan,
        const ai4_v3_row_hess_plan * row_plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms = nullptr);

// L2-flushed real-data GPU microbenchmark comparing all formats.
int ai4_v3_cuda_self_bench(int64_t M, int64_t K, int iters);

// Release calling thread's cached CUDA factorization scratch (d_A, d_G, cuBLAS handle) cleanly before downstream stages.
void ai4_v3_cuda_release_thread_cache();

// Test-only failure injection: when >= 1, causes the N-th subsequent CUDA inter-128 LDLQ GEMM call to fail cleanly.
void ai4_v3_cuda_set_test_fail_next_ldlq(int fail_after_n);
#endif
