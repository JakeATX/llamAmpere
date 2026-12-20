#pragma once

// Shared host/CPU contract and pure arithmetic/indexing helpers for LLAMA_NANO_MMID2
// (routed-expert MUL_MAT_ID decode kernels for MXFP4 and AIF25_V3 / AIF25_V3_128 on sm_86).
// Zero CUDA runtime dependency so pure-CPU unit tests can verify every invariant directly.

#include "ggml.h"
#include "ggml-aif25v3.h"
#include "../ggml-nano-mmid2.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

static constexpr int NANO_MMID2_MAX_TOK             = 8;
static constexpr int NANO_MMID2_MXFP4_MAX_TOK_SM86  = 7; // matches get_mmvq_mmid_max_batch(MXFP4, sm_86)
static constexpr int NANO_MMID2_AIF25_SMALL_MAX_TOK = 5; // default UP cutoff; n=6..8 regressed vs stock on sm_86
static constexpr int NANO_MMID2_MAX_ROUTES      = 128;
static constexpr int NANO_MMID2_NUM_FIRES       = 8;

// MXFP4 doubled E2M1 codebook bytes from ggml-common.h (kvalues_fp4) packed into 4 LE u32 words:
//   [0..3]   = {  0,  1,  2,  3 }
//   [4..7]   = {  4,  6,  8, 12 }
//   [8..11]  = {  0, -1, -2, -3 }
//   [12..15] = { -4, -6, -8,-12 }
static constexpr uint32_t NANO_MXFP4_LUT_W0 = 0x03020100u;
static constexpr uint32_t NANO_MXFP4_LUT_W1 = 0x0C080604u;
static constexpr uint32_t NANO_MXFP4_LUT_W2 = 0xFDFEFF00u;
static constexpr uint32_t NANO_MXFP4_LUT_W3 = 0xF4F8FAFCu;

static constexpr int NANO_MXFP4_QK         = 32;
static constexpr int NANO_MXFP4_BLK_BYTES  = 17; // uint8_t e + uint8_t qs[16]
static constexpr int NANO_MXFP4_SM_MAX_NB  = 64; // K <= 2048 -> small-K path (<= 64 blocks/row)
static constexpr int NANO_MXFP4_LG_MIN_NB  = 64; // K >= 2048 -> large-K path (>= 64 blocks/row)

enum nano_mmid2_route {
    NANO_MMID2_ROUTE_NONE = 0,
    NANO_MMID2_ROUTE_MXFP4_SMALL_T1 = 1, // fire idx 0
    NANO_MMID2_ROUTE_MXFP4_SMALL_TN = 2, // fire idx 1
    NANO_MMID2_ROUTE_MXFP4_LARGE_T1 = 3, // fire idx 2
    NANO_MMID2_ROUTE_MXFP4_LARGE_TN = 4, // fire idx 3
    NANO_MMID2_ROUTE_AIF25_SMALL_T1 = 5, // fire idx 4
    NANO_MMID2_ROUTE_AIF25_SMALL_TN = 6, // fire idx 5
    NANO_MMID2_ROUTE_AIF25_LARGE_T1 = 7, // fire idx 6
    NANO_MMID2_ROUTE_AIF25_LARGE_TN = 8, // fire idx 7
};

struct nano_mmid2_desc {
    enum ggml_type wtype;
    enum ggml_type xtype;
    enum ggml_type ytype;
    enum ggml_type itype;
    int64_t K;
    int64_t M;
    int64_t n_exp;
    int64_t ne03;
    int64_t ne10;
    int64_t ne11;
    int64_t ne12;
    int64_t ne13;
    int64_t n_ids;
    int64_t n_tok;
    int64_t ne0;
    int64_t ne1;
    int64_t ne2;
    int64_t ne3;
    size_t  w_nb0;
    size_t  w_nb1;
    size_t  w_nb2;
    size_t  w_nb3;
    size_t  x_nb0;
    size_t  x_nb1;
    size_t  x_nb2;
    size_t  y_nb0;
    size_t  y_nb1;
    size_t  y_nb2;
    size_t  i_nb0;
    size_t  i_nb1;
    uintptr_t w_addr;
    bool    w_is_host;
    bool    has_extra_src;
    bool    nano;
    bool    cache_bank;
    bool    bucket;
};

struct nano_mmid2_policy {
    bool allow_mxfp4;
    bool allow_aif25;
    bool aif25_master_on;
    int  mxfp4_max_tok; // <= get_mmvq_mmid_max_batch(GGML_TYPE_MXFP4, cc); e.g. 7 on sm_86
    bool test_shapes = false;
    bool allow_large = false; // default OFF: large-K (DOWN) regressed vs stock on sm_86
    int  aif25_small_max_tok = NANO_MMID2_AIF25_SMALL_MAX_TOK;
};

static inline nano_mmid2_desc nano_mmid2_desc_from_tensor(const ggml_tensor * dst, bool w_is_host) {
    nano_mmid2_desc d = {};
    if (dst == nullptr || dst->op != GGML_OP_MUL_MAT_ID) {
        return d;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (src0 == nullptr || src1 == nullptr || ids == nullptr || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return d;
    }
    d.wtype     = src0->type;
    d.xtype     = src1->type;
    d.ytype     = dst->type;
    d.itype     = ids->type;
    d.K         = src0->ne[0];
    d.M         = src0->ne[1];
    d.n_exp     = src0->ne[2];
    d.ne03      = src0->ne[3];
    d.ne10      = src1->ne[0];
    d.ne11      = src1->ne[1];
    d.ne12      = src1->ne[2];
    d.ne13      = src1->ne[3];
    d.n_ids     = ids->ne[0];
    d.n_tok     = ids->ne[1];
    d.ne0       = dst->ne[0];
    d.ne1       = dst->ne[1];
    d.ne2       = dst->ne[2];
    d.ne3       = dst->ne[3];
    d.w_nb0     = src0->nb[0];
    d.w_nb1     = src0->nb[1];
    d.w_nb2     = src0->nb[2];
    d.w_nb3     = src0->nb[3];
    d.x_nb0     = src1->nb[0];
    d.x_nb1     = src1->nb[1];
    d.x_nb2     = src1->nb[2];
    d.y_nb0     = dst->nb[0];
    d.y_nb1     = dst->nb[1];
    d.y_nb2     = dst->nb[2];
    d.i_nb0     = ids->nb[0];
    d.i_nb1     = ids->nb[1];
    d.w_addr    = reinterpret_cast<uintptr_t>(src0->data);
    d.w_is_host = w_is_host;
    for (int i = 3; i < GGML_MAX_SRC; ++i) {
        d.has_extra_src |= dst->src[i] != nullptr;
    }
    d.nano = dst->op_params[GGML_MMID_NANO_PARAM] == GGML_MMID_NANO_TAG;
    d.cache_bank = std::strncmp(src0->name, "moe_cache.", 10) == 0;
    if (std::memchr(src0->name, 0, sizeof(src0->name))) {
        d.bucket = std::strstr(src0->name, "_exps_hot.weight") || std::strstr(src0->name, "_exps_cold.weight");
    }
    return d;
}

static inline bool nano_mmid2_parse_bool_env(const char * val, bool def_val) {
    if (val == nullptr || val[0] == '\0') {
        return def_val;
    }
    return std::atoi(val) != 0;
}

static inline enum nano_mmid2_route nano_mmid2_classify(
        const nano_mmid2_desc & d,
        const nano_mmid2_policy & pol,
        bool require_nonnull_data) {
    if (d.has_extra_src || d.w_is_host) {
        return NANO_MMID2_ROUTE_NONE;
    }
    if (d.xtype != GGML_TYPE_F32 || d.ytype != GGML_TYPE_F32 || d.itype != GGML_TYPE_I32) {
        return NANO_MMID2_ROUTE_NONE;
    }
    if (d.ne03 != 1 || d.ne13 != 1 || d.ne3 != 1) {
        return NANO_MMID2_ROUTE_NONE;
    }
    if (d.K <= 0 || d.K > 8192 || d.M <= 1 || d.M > 4096 || d.n_exp <= 0 || d.n_exp > 65535 ||
            d.n_tok <= 0 || d.n_tok > NANO_MMID2_MAX_TOK || d.n_ids <= 0 ||
            d.n_ids > d.n_exp || d.n_ids > NANO_MMID2_MAX_ROUTES / d.n_tok) {
        return NANO_MMID2_ROUTE_NONE;
    }
    if (d.ne10 != d.K || d.ne12 != d.n_tok || d.ne0 != d.M || d.ne1 != d.n_ids || d.ne2 != d.n_tok ||
            (d.ne11 != 1 && d.ne11 != d.n_ids)) {
        return NANO_MMID2_ROUTE_NONE;
    }
    if (!pol.test_shapes) {
        // The FFN axis is split across cards for both projections (equal or 1:3 split).
        const bool up = d.K == 768 && d.ne11 == 1;
        const bool down = d.M == 768 && d.ne11 == 10;
        const int64_t ffn = up ? d.M : d.K;
        const bool bank = d.n_exp == 512 || d.cache_bank || (d.bucket && d.n_exp < 512);
        if (!d.nano || d.n_ids != 10 || !bank || (!up && !down) ||
                (ffn != 4096 && ffn != 2048 && ffn != 1024 && ffn != 3072) ||
                (down && !pol.allow_large)) {
            return NANO_MMID2_ROUTE_NONE;
        }
    }
    if (d.x_nb0 != sizeof(float) || d.x_nb1 != sizeof(float) * d.K || d.x_nb2 != d.x_nb1 * d.ne11 ||
            d.y_nb0 != sizeof(float) || d.y_nb1 != sizeof(float) * d.M || d.y_nb2 != d.y_nb1 * d.n_ids) {
        return NANO_MMID2_ROUTE_NONE;
    }
    if (d.i_nb0 != sizeof(int32_t) || d.i_nb1 % sizeof(int32_t) != 0 ||
            d.i_nb1 < sizeof(int32_t) * d.n_ids || d.i_nb1 > 65536 * sizeof(int32_t)) {
        return NANO_MMID2_ROUTE_NONE;
    }
    if (d.w_nb2 > INT32_MAX || d.w_nb2 > SIZE_MAX / (size_t) d.n_exp ||
            d.w_nb3 != d.w_nb2 * (size_t) d.n_exp || d.w_addr > UINTPTR_MAX - d.w_nb3) {
        return NANO_MMID2_ROUTE_NONE;
    }
    if (require_nonnull_data && d.w_addr == 0) {
        return NANO_MMID2_ROUTE_NONE;
    }
    if ((d.w_addr & 15u) != 0u || (d.w_nb2 & 15u) != 0u) {
        return NANO_MMID2_ROUTE_NONE;
    }

    if (d.wtype == GGML_TYPE_MXFP4) {
        // Fall back to stock MMQ above get_mmvq_mmid_max_batch(MXFP4, cc) so activation
        // precision (FP32 D4 scales in MMQ vs FP16 scales in MMVQ) is never altered.
        if (!pol.allow_mxfp4 || pol.mxfp4_max_tok <= 0 || d.n_tok > pol.mxfp4_max_tok) {
            return NANO_MMID2_ROUTE_NONE;
        }
        if ((d.K % NANO_MXFP4_QK) != 0) {
            return NANO_MMID2_ROUTE_NONE;
        }
        const int64_t nb = d.K / NANO_MXFP4_QK;
        const size_t row_bytes = (size_t) nb * NANO_MXFP4_BLK_BYTES;
        if (d.w_nb0 != NANO_MXFP4_BLK_BYTES || d.w_nb1 != row_bytes || d.w_nb2 < row_bytes * (size_t) d.M || d.w_nb2 % row_bytes != 0) {
            return NANO_MMID2_ROUTE_NONE;
        }
        // Small-K path: K in {256, 512, 768, 1024, 1280, 1536, 1792} (nb < 64, nb % 8 == 0, even M -> 2*row_bytes % 16 == 0)
        if (nb < NANO_MXFP4_SM_MAX_NB && (nb % 8) == 0 && (d.M % 2) == 0) {
            return d.n_tok == 1 ? NANO_MMID2_ROUTE_MXFP4_SMALL_T1 : NANO_MMID2_ROUTE_MXFP4_SMALL_TN;
        }
        // Large-K path: K >= 2048, K % 512 == 0 (nb >= 64, nb % 16 == 0 -> row_bytes % 16 == 0, any M)
        if (nb >= NANO_MXFP4_LG_MIN_NB && (nb % 16) == 0) {
            if (!pol.allow_large) {
                return NANO_MMID2_ROUTE_NONE;
            }
            return d.n_tok == 1 ? NANO_MMID2_ROUTE_MXFP4_LARGE_T1 : NANO_MMID2_ROUTE_MXFP4_LARGE_TN;
        }
        return NANO_MMID2_ROUTE_NONE;
    }

    if (ggml_is_aif25_v3(d.wtype)) {
        if (!pol.allow_aif25 || !pol.aif25_master_on) {
            return NANO_MMID2_ROUTE_NONE;
        }
        // Match stock aif25v3.cu dispatch: above the ballot path (n_tok > 5 or n_routes > 64),
        // stock only uses the 3-chain tile_imma reduction when avg_tok <= 6.0 (n_routes <= 6 * n_exp).
        const int64_t n_routes = d.n_ids * d.n_tok;
        if (d.n_tok > 1 && (d.n_tok > 5 || n_routes > 64) && n_routes > 6 * d.n_exp) {
            return NANO_MMID2_ROUTE_NONE;
        }
        const int span = ggml_aif25_v3_span(d.wtype);
        if (span == 0 || d.K < span || (d.K % span) != 0) {
            return NANO_MMID2_ROUTE_NONE;
        }
        if ((d.M % AIF25_V3_SLAB_ROWS) != 0) {
            return NANO_MMID2_ROUTE_NONE;
        }
        const size_t span_b = (span == 256) ? AIF25_V3_SPAN256_BYTES : AIF25_V3_SPAN128_BYTES;
        const size_t type_b = ggml_type_size(d.wtype);
        if (type_b * AIF25_V3_SLAB_ROWS != span_b) {
            return NANO_MMID2_ROUTE_NONE;
        }
        const size_t row_b  = (size_t) (d.K / span) * type_b; // == ((K / span) * span_b) / 16
        const size_t exp_b  = row_b * (size_t) d.M;
        if (d.w_nb0 != type_b || d.w_nb1 != row_b || d.w_nb2 < exp_b || d.w_nb2 % span_b != 0) {
            return NANO_MMID2_ROUTE_NONE;
        }
        const int64_t nch = d.K / AIF25_V3_CHUNK_K;
        // Small-K path: nch in {4, 6, 8} (e.g. K=512, 768, 1024; 1 warp per chunk, multi-slab up to 4)
        if (nch == 4 || nch == 6 || nch == 8) {
            if (pol.aif25_small_max_tok <= 0 || d.n_tok > pol.aif25_small_max_tok) {
                return NANO_MMID2_ROUTE_NONE;
            }
            return d.n_tok == 1 ? NANO_MMID2_ROUTE_AIF25_SMALL_T1 : NANO_MMID2_ROUTE_AIF25_SMALL_TN;
        }
        // Large-K path: nch >= 16 (e.g. K=2048, 3072, 4096, 6144, 8192; 8-warp WHT-overlapped + exact 3-chain reduction)
        if (nch >= 16) {
            if (!pol.allow_large) {
                return NANO_MMID2_ROUTE_NONE;
            }
            return d.n_tok == 1 ? NANO_MMID2_ROUTE_AIF25_LARGE_T1 : NANO_MMID2_ROUTE_AIF25_LARGE_TN;
        }
        return NANO_MMID2_ROUTE_NONE;
    }

    return NANO_MMID2_ROUTE_NONE;
}

// Pure-C++ mirror of CUDA __byte_perm(a, b, sel) (default mode: low 3 bits of each selector nibble)
static inline uint32_t nano_mmid2_host_byte_perm(uint32_t a, uint32_t b, uint32_t sel) {
    uint8_t src[8];
    src[0] = (uint8_t) (a >>  0); src[1] = (uint8_t) (a >>  8);
    src[2] = (uint8_t) (a >> 16); src[3] = (uint8_t) (a >> 24);
    src[4] = (uint8_t) (b >>  0); src[5] = (uint8_t) (b >>  8);
    src[6] = (uint8_t) (b >> 16); src[7] = (uint8_t) (b >> 24);
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t idx = (sel >> (4 * i)) & 7u;
        out |= ((uint32_t) src[idx]) << (8 * i);
    }
    return out;
}

// Pure-C++ mirror of CUDA __funnelshift_r(lo, hi, shift)
static inline uint32_t nano_mmid2_host_funnelshift_r(uint32_t lo, uint32_t hi, uint32_t shift) {
    const uint32_t s = shift & 31u;
    if (s == 0u) {
        return lo;
    }
    return (lo >> s) | (hi << (32u - s));
}

// Pure-C++ mirror of our 6-PRMT register-constant MXFP4 interleaved decoder
static inline void nano_mmid2_host_mxfp4_decode_interleaved(uint32_t q4, uint32_t & out_x, uint32_t & out_y) {
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t l0  = nano_mmid2_host_byte_perm(NANO_MXFP4_LUT_W0, NANO_MXFP4_LUT_W1, q4);
    const uint32_t h0  = nano_mmid2_host_byte_perm(NANO_MXFP4_LUT_W2, NANO_MXFP4_LUT_W3, q4);
    const uint32_t l1  = nano_mmid2_host_byte_perm(NANO_MXFP4_LUT_W0, NANO_MXFP4_LUT_W1, q4 >> 16);
    const uint32_t h1  = nano_mmid2_host_byte_perm(NANO_MXFP4_LUT_W2, NANO_MXFP4_LUT_W3, q4 >> 16);
    out_x = nano_mmid2_host_byte_perm(l0, h0, sel);
    out_y = nano_mmid2_host_byte_perm(l1, h1, sel >> 16);
}

// Pure-C++ mirror of SMEM 17-byte block_mxfp4 half-block extraction from a 4B-aligned word buffer
static inline void nano_mmid2_host_mxfp4_extract_half(
        const uint32_t * sb_u32, int local_blk, int half_idx,
        uint8_t & e_out, uint32_t & q4_0_out, uint32_t & q4_1_out) {
    const int off_b = local_blk * NANO_MXFP4_BLK_BYTES;
    const int w_e   = off_b >> 2;
    const int r_e   = off_b & 3;
    e_out = (uint8_t) ((sb_u32[w_e] >> (r_e * 8)) & 0xFFu);

    const int off_q = off_b + 1 + 8 * half_idx;
    const int w_q   = off_q >> 2;
    const uint32_t sh_q = (uint32_t) ((off_q & 3) * 8);
    const uint32_t u0 = sb_u32[w_q + 0];
    const uint32_t u1 = sb_u32[w_q + 1];
    const uint32_t u2 = sb_u32[(off_q + 7) >> 2];
    q4_0_out = nano_mmid2_host_funnelshift_r(u0, u1, sh_q);
    q4_1_out = nano_mmid2_host_funnelshift_r(u1, u2, sh_q);
}

// Swizzled Q8_1 byte index within a 32-element block matching mxfp4_decode_interleaved:
// element j in [0..31] -> 2*(j % 16) + (j / 16)
static inline int nano_mmid2_q8_swizzle_idx(int j) {
    return 2 * (j & 15) + (j >> 4);
}
