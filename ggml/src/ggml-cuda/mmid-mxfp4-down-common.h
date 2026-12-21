#pragma once

// Shared host/CPU contract and pure arithmetic/indexing helpers for LLAMA_NANO_MMID_DOWN
// (sm_86 large-K MXFP4 routed-expert MUL_MAT_ID decode/verify kernel, e.g. ffn_moe_down M=768, K=4096).
// Zero CUDA runtime dependency so pure-CPU unit tests can verify every invariant directly.

#include "ggml.h"
#include "ggml-defaults.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

static constexpr int MMID_MXFP4_DOWN_QK          = 32;
static constexpr int MMID_MXFP4_DOWN_BLK_BYTES   = 17;  // uint8_t e + uint8_t qs[16]
static constexpr int MMID_MXFP4_DOWN_MIN_K       = 2048; // nb >= 64
static constexpr int MMID_MXFP4_DOWN_MAX_K       = 16384;
static constexpr int MMID_MXFP4_DOWN_K_ALIGN     = 512; // nb % 16 == 0 -> row_bytes % 16 == 0
static constexpr int MMID_MXFP4_DOWN_MAX_M       = 65536;
static constexpr int MMID_MXFP4_DOWN_MAX_EXP     = 65535;
static constexpr int MMID_MXFP4_DOWN_MAX_TOK     = 8;
static constexpr int MMID_MXFP4_DOWN_MAX_ROUTES  = 128;

// MXFP4 doubled E2M1 codebook bytes (kvalues_mxfp4) packed into 4 LE u32 words:
//   [0..3]   = {  0,  1,  2,  3 }
//   [4..7]   = {  4,  6,  8, 12 }
//   [8..11]  = {  0, -1, -2, -3 }
//   [12..15] = { -4, -6, -8,-12 }
static constexpr uint32_t MMID_MXFP4_DOWN_LUT_W0 = 0x03020100u;
static constexpr uint32_t MMID_MXFP4_DOWN_LUT_W1 = 0x0C080604u;
static constexpr uint32_t MMID_MXFP4_DOWN_LUT_W2 = 0xFDFEFF00u;
static constexpr uint32_t MMID_MXFP4_DOWN_LUT_W3 = 0xF4F8FAFCu;

struct mmid_mxfp4_down_desc {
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
    uintptr_t x_addr;
    uintptr_t y_addr;
    uintptr_t i_addr;
    bool    w_is_host;
    bool    has_extra_src;
};

struct mmid_mxfp4_down_policy {
    bool enabled;
    int  max_tok;      // 1..MMID_MXFP4_DOWN_MAX_TOK
    bool allow_bcast_x = false; // default false: only claim true DOWN (ne11 == n_ids); true allows ne11 == 1
};

static inline bool mmid_mxfp4_down_parse_bool_env(const char * val, bool def_val) {
    if (val == nullptr || val[0] == '\0') {
        return def_val;
    }
    return std::atoi(val) != 0;
}

static inline bool mmid_mxfp4_down_env_enabled_str(const char * val, const char * defaults_val) {
    return mmid_mxfp4_down_parse_bool_env(val, !ggml_defaults_legacy_str(defaults_val));
}

static inline int mmid_mxfp4_down_parse_max_tok_env(const char * val, int def_val) {
    if (val == nullptr || val[0] == '\0') {
        return def_val;
    }
    const int parsed = std::atoi(val);
    if (parsed <= 0) {
        return 0;
    }
    return parsed > MMID_MXFP4_DOWN_MAX_TOK ? MMID_MXFP4_DOWN_MAX_TOK : parsed;
}

static inline mmid_mxfp4_down_desc mmid_mxfp4_down_desc_from_tensor(const ggml_tensor * dst, bool w_is_host) {
    mmid_mxfp4_down_desc d = {};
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
    d.x_addr    = reinterpret_cast<uintptr_t>(src1->data);
    d.y_addr    = reinterpret_cast<uintptr_t>(dst->data);
    d.i_addr    = reinterpret_cast<uintptr_t>(ids->data);
    d.w_is_host = w_is_host;
    for (int i = 3; i < GGML_MAX_SRC; ++i) {
        d.has_extra_src |= dst->src[i] != nullptr;
    }
    return d;
}

static inline bool mmid_mxfp4_down_supported(
        const mmid_mxfp4_down_desc & d,
        const mmid_mxfp4_down_policy & pol,
        bool require_nonnull_data) {
    if (!pol.enabled || pol.max_tok <= 0) {
        return false;
    }
    if (d.has_extra_src || d.w_is_host) {
        return false;
    }
    if (d.wtype != GGML_TYPE_MXFP4 || d.xtype != GGML_TYPE_F32 ||
            d.ytype != GGML_TYPE_F32 || d.itype != GGML_TYPE_I32) {
        return false;
    }
    if (d.ne03 != 1 || d.ne13 != 1 || d.ne3 != 1) {
        return false;
    }
    const int eff_max_tok = pol.max_tok > MMID_MXFP4_DOWN_MAX_TOK ? MMID_MXFP4_DOWN_MAX_TOK : pol.max_tok;
    if (d.K < MMID_MXFP4_DOWN_MIN_K || d.K > MMID_MXFP4_DOWN_MAX_K || (d.K % MMID_MXFP4_DOWN_K_ALIGN) != 0) {
        return false;
    }
    if (d.M <= 0 || d.M > MMID_MXFP4_DOWN_MAX_M || d.n_exp <= 0 || d.n_exp > MMID_MXFP4_DOWN_MAX_EXP) {
        return false;
    }
    if (d.n_tok <= 0 || d.n_tok > eff_max_tok || d.n_ids <= 0 ||
            d.n_ids > MMID_MXFP4_DOWN_MAX_ROUTES / d.n_tok) {
        return false;
    }
    if (d.ne10 != d.K || d.ne12 != d.n_tok || d.ne0 != d.M || d.ne1 != d.n_ids || d.ne2 != d.n_tok ||
            (d.ne11 != d.n_ids && !(pol.allow_bcast_x && d.ne11 == 1))) {
        return false;
    }

    // Weight layout: contiguous rows of 17-byte MXFP4 blocks, 16-byte aligned expert base & stride.
    const int64_t nb = d.K / MMID_MXFP4_DOWN_QK;
    const size_t row_bytes = (size_t) nb * MMID_MXFP4_DOWN_BLK_BYTES;
    if (d.w_nb0 != MMID_MXFP4_DOWN_BLK_BYTES || d.w_nb1 != row_bytes ||
            d.w_nb2 < row_bytes * (size_t) d.M || (d.w_nb2 & 15u) != 0u) {
        return false;
    }
    if (d.w_nb2 > (size_t) std::numeric_limits<int64_t>::max() / (size_t) d.n_exp ||
            d.w_nb3 < d.w_nb2 * (size_t) d.n_exp) {
        return false;
    }

    // Activation & output strides: 4-byte contiguous inner dimension; outer strides may be padded.
    if (d.x_nb0 != sizeof(float) || (d.x_nb1 % sizeof(float)) != 0 || (d.x_nb2 % sizeof(float)) != 0 ||
            d.x_nb1 < sizeof(float) * (size_t) d.K || d.x_nb2 < d.x_nb1 * (size_t) d.ne11) {
        return false;
    }
    if (d.y_nb0 != sizeof(float) || (d.y_nb1 % sizeof(float)) != 0 || (d.y_nb2 % sizeof(float)) != 0 ||
            d.y_nb1 < sizeof(float) * (size_t) d.M || d.y_nb2 < d.y_nb1 * (size_t) d.n_ids) {
        return false;
    }
    if (d.i_nb0 != sizeof(int32_t) || (d.i_nb1 % sizeof(int32_t)) != 0 ||
            d.i_nb1 < sizeof(int32_t) * (size_t) d.n_ids || d.i_nb1 > 65536u * sizeof(int32_t)) {
        return false;
    }

    if (require_nonnull_data) {
        if (d.w_addr == 0 || d.x_addr == 0 || d.y_addr == 0 || d.i_addr == 0) {
            return false;
        }
        if (d.w_addr > UINTPTR_MAX - d.w_nb2 * (size_t) d.n_exp) {
            return false;
        }
    }
    if ((d.w_addr & 15u) != 0u || ((d.x_addr | d.y_addr | d.i_addr) & 3u) != 0u) {
        return false;
    }

    return true;
}

// Scratch layout for SoA pre-quantized swizzled Q8_1 activations:
//   q8_qs: [n_xvecs, nb, 32] int8_t  (32B-aligned per block -> 128-bit int4 loads)
//   q8_d : [n_xvecs, nb]     half    (aligned to 256B after q8_qs)
static inline size_t mmid_mxfp4_down_q8_qs_bytes(int64_t n_xvecs, int64_t nb) {
    return (size_t) n_xvecs * (size_t) nb * 32u;
}

static inline size_t mmid_mxfp4_down_q8_d_offset(int64_t n_xvecs, int64_t nb) {
    const size_t qs_b = mmid_mxfp4_down_q8_qs_bytes(n_xvecs, nb);
    return (qs_b + 255u) & ~size_t(255u);
}

static inline size_t mmid_mxfp4_down_scratch_bytes(int64_t n_xvecs, int64_t nb) {
    const size_t d_off = mmid_mxfp4_down_q8_d_offset(n_xvecs, nb);
    const size_t d_b   = (size_t) n_xvecs * (size_t) nb * sizeof(uint16_t);
    return (d_off + d_b + 255u) & ~size_t(255u);
}

// Pure-C++ mirrors of device bit-manipulation primitives for unit testing
static inline uint32_t mmid_mxfp4_down_host_byte_perm(uint32_t a, uint32_t b, uint32_t sel) {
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

static inline uint32_t mmid_mxfp4_down_host_funnelshift_r(uint32_t lo, uint32_t hi, uint32_t shift) {
    const uint32_t s = shift & 31u;
    return (s == 0u) ? lo : ((lo >> s) | (hi << (32u - s)));
}

static inline void mmid_mxfp4_down_host_decode_interleaved(uint32_t q4, uint32_t & out_x, uint32_t & out_y) {
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t l0  = mmid_mxfp4_down_host_byte_perm(MMID_MXFP4_DOWN_LUT_W0, MMID_MXFP4_DOWN_LUT_W1, q4);
    const uint32_t h0  = mmid_mxfp4_down_host_byte_perm(MMID_MXFP4_DOWN_LUT_W2, MMID_MXFP4_DOWN_LUT_W3, q4);
    const uint32_t l1  = mmid_mxfp4_down_host_byte_perm(MMID_MXFP4_DOWN_LUT_W0, MMID_MXFP4_DOWN_LUT_W1, q4 >> 16);
    const uint32_t h1  = mmid_mxfp4_down_host_byte_perm(MMID_MXFP4_DOWN_LUT_W2, MMID_MXFP4_DOWN_LUT_W3, q4 >> 16);
    out_x = mmid_mxfp4_down_host_byte_perm(l0, h0, sel);
    out_y = mmid_mxfp4_down_host_byte_perm(l1, h1, sel >> 16);
}

static inline void mmid_mxfp4_down_host_extract_half(
        const uint32_t * sb_u32, int local_blk, int half_idx,
        uint8_t & e_out, uint32_t & q4_0_out, uint32_t & q4_1_out) {
    const int off_b = local_blk * MMID_MXFP4_DOWN_BLK_BYTES;
    const int w_e   = off_b >> 2;
    const int r_e   = off_b & 3;
    e_out = (uint8_t) ((sb_u32[w_e] >> (r_e * 8)) & 0xFFu);

    const int off_q = off_b + 1 + 8 * half_idx;
    const int w_q   = off_q >> 2;
    const uint32_t sh_q = (uint32_t) ((off_q & 3) * 8);
    const uint32_t u0 = sb_u32[w_q + 0];
    const uint32_t u1 = sb_u32[w_q + 1];
    const uint32_t u2 = sb_u32[(off_q + 7) >> 2];
    q4_0_out = mmid_mxfp4_down_host_funnelshift_r(u0, u1, sh_q);
    q4_1_out = mmid_mxfp4_down_host_funnelshift_r(u1, u2, sh_q);
}

// Swizzled Q8_1 byte position for element j in [0..31]
static inline int mmid_mxfp4_down_q8_swizzle_idx(int j) {
    return 2 * (j & 15) + (j >> 4);
}
