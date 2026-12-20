#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__)
#    define TOPK_HIST_HD __host__ __device__ __forceinline__
#else
#    define TOPK_HIST_HD inline
#endif

// [TOPK_HIST_DIRECT] Multi-CTA 12-bit histogram Top-K selector (k <= 2048, nrows <= 32, ncols up to 16M)
// + direct sparse-index builder for FlashAttention (replacing O(n_kv) mask scan and optional TOP_K_MASK elision).
static constexpr int     TOPK_HIST_BITS     = 12;
static constexpr int     TOPK_HIST_SHIFT    = 32 - TOPK_HIST_BITS; // 20
static constexpr int     TOPK_HIST_BINS     = 1 << TOPK_HIST_BITS; // 4096
static constexpr int     TOPK_HIST_EQ_CAP   = 16384;               // L2 boundary-bucket capacity before streaming fallback
static constexpr int     TOPK_HIST_META     = 8;                   // [0]=b_thresh [1]=n_gt [2]=rem_eq [3]=count_eq [4]=gt_cnt [5]=eq_cnt
static constexpr int     TOPK_HIST_MIN_K    = 65;                  // keep small-k (<=64) vocab top-k on existing split/tiled paths
static constexpr int     TOPK_HIST_MAX_K    = 2048;
static constexpr int     TOPK_HIST_MAX_ROWS = 32;
static constexpr int64_t TOPK_HIST_MAX_COLS = 1LL << 24;           // 16,777,216 (covers 1M+ contexts)

// Special single-value 12-bit bins in topk_hist_ord_key:
//   bin 0    (0x000) contains EXCLUSIVELY NaN       (key = 0x00000000u)
//   bin 7    (0x007) contains EXCLUSIVELY -INFINITY (key = 0x007fffffu)
//   bin 4088 (0xff8) contains EXCLUSIVELY +INFINITY (key = 0xff800000u)
static constexpr int TOPK_HIST_BIN_NAN  = 0;
static constexpr int TOPK_HIST_BIN_NINF = 7;
static constexpr int TOPK_HIST_BIN_PINF = 4088;

// Strict opt-in flag parser: GGML_CUDA_TOPK_HIST_DIRECT=1 enables; default OFF.
static constexpr bool ggml_cuda_topk_hist_direct_flag_enabled(const char * flag) {
    return flag != nullptr && flag[0] == '1' && flag[1] == '\0';
}

// Order-preserving uint32 key for IEEE-754 float32:
//   NaN -> 0u (strictly below -INFINITY = 0x007fffffu)
//   -0.0f collapsed to +0.0f (0x80000000u)
//   Larger key <=> larger float value (ties broken by smaller column index).
static TOPK_HIST_HD uint32_t topk_hist_ord_key(const float v) {
    uint32_t b = 0u;
#if defined(__CUDA_ARCH__)
    b = __float_as_uint(v);
#else
    std::memcpy(&b, &v, sizeof(b));
#endif
    if ((b & 0x7fffffffu) > 0x7f800000u) {
        return 0u;
    }
    if (b == 0x80000000u) {
        b = 0u;
    }
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Eligible shapes for multi-CTA histogram Top-K (or identity fill when ncols == k <= 2048).
static constexpr bool ggml_cuda_topk_hist_direct_top_k_fits(int64_t ncols, int64_t nrows, int64_t k) {
    if (nrows < 1 || nrows > TOPK_HIST_MAX_ROWS || k < 1 || k > TOPK_HIST_MAX_K || ncols < k || ncols > TOPK_HIST_MAX_COLS) {
        return false;
    }
    if (ncols == k) {
        return true; // identity 0..k-1 fast path (covers n_kv <= 2048)
    }
    return k >= TOPK_HIST_MIN_K;
}

// Pick tile_cols (multiple of 1024) targeting ~84..256 CTAs across (n_tiles * nrows) to saturate sm_86 SMs.
static constexpr int ggml_cuda_topk_hist_direct_tile_cols(int64_t ncols, int64_t nrows) {
    const int64_t total = ncols * nrows;
    int tile_cols = 1024;
    if (total > 1024LL * 256) {
        tile_cols = 2048;
    }
    if (total > 2048LL * 256) {
        tile_cols = 4096;
    }
    if (total > 4096LL * 256) {
        tile_cols = 8192;
    }
    if (total > 8192LL * 256) {
        tile_cols = 16384;
    }
    if (total > 16384LL * 256) {
        tile_cols = 32768;
    }
    if (total > 32768LL * 256) {
        tile_cols = 65536;
    }
    return tile_cols;
}

#ifdef GGML_COMMON_DECL_C
// Guard against accidental C inclusion
#endif

#if defined(__cplusplus) && !defined(TOPK_HIST_DIRECT_NO_GGML)
#include "ggml.h"

// Structural matcher for simple GGML_OP_TOP_K_MASK feeding GGML_OP_FLASH_ATTN_EXT.
// Matches only the plain (mask, top_k) form (op_params[0]==0, no score/blocks/extra, F16 mask, I32 top_k <= 2048).
static inline bool ggml_cuda_topk_hist_direct_match_fa_mask(
        const ggml_tensor *  fa,
        const ggml_tensor ** out_sel,
        const ggml_tensor ** out_orig_mask,
        const ggml_tensor ** out_top_k) {
    if (fa == nullptr || fa->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const ggml_tensor * Q   = fa->src[0];
    const ggml_tensor * K   = fa->src[1];
    const ggml_tensor * V   = fa->src[2];
    const ggml_tensor * sel = fa->src[3];
    if (Q == nullptr || K == nullptr || V == nullptr || sel == nullptr) {
        return false;
    }
    if (sel->op != GGML_OP_TOP_K_MASK || sel->op_params[0] != 0) {
        return false;
    }
    if (sel->src[2] != nullptr || sel->src[3] != nullptr || sel->src[4] != nullptr) {
        return false;
    }
    const ggml_tensor * orig_mask = sel->src[0];
    const ggml_tensor * top_k     = sel->src[1];
    if (orig_mask == nullptr || top_k == nullptr) {
        return false;
    }
    if (sel->type != GGML_TYPE_F16 || orig_mask->type != GGML_TYPE_F16 || top_k->type != GGML_TYPE_I32) {
        return false;
    }
    if (sel->ne[2] != 1 || orig_mask->ne[2] != 1 || top_k->ne[2] != 1) {
        return false;
    }
    if (orig_mask->ne[0] != sel->ne[0] || sel->ne[0] != K->ne[1]) {
        return false;
    }
    if (sel->ne[1] < Q->ne[1] || top_k->ne[1] < Q->ne[1] || orig_mask->ne[1] < 1) {
        return false;
    }
    if (top_k->ne[3] != sel->ne[3] || orig_mask->ne[3] < 1) {
        return false;
    }
    if (top_k->ne[0] < 1 || top_k->ne[0] > TOPK_HIST_MAX_K) {
        return false;
    }
    if (top_k->nb[0] != sizeof(int32_t) || (top_k->nb[1] % sizeof(int32_t)) != 0 || (top_k->nb[3] % sizeof(int32_t)) != 0) {
        return false;
    }
    if (orig_mask->nb[0] != sizeof(uint16_t) || (orig_mask->nb[1] % sizeof(uint16_t)) != 0 || (orig_mask->nb[3] % sizeof(uint16_t)) != 0) {
        return false;
    }
    if (fa->src[8] != nullptr || fa->src[9] != nullptr) {
        return false;
    }
    int32_t n_kv_max = 0;
    std::memcpy(&n_kv_max, fa->op_params + 4, sizeof(int32_t));
    if (n_kv_max <= 0) {
        return false;
    }
    if (out_sel != nullptr) {
        *out_sel = sel;
    }
    if (out_orig_mask != nullptr) {
        *out_orig_mask = orig_mask;
    }
    if (out_top_k != nullptr) {
        *out_top_k = top_k;
    }
    return true;
}
#endif // __cplusplus && !TOPK_HIST_DIRECT_NO_GGML
