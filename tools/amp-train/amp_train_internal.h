#pragma once

#include "amp_train.h"

#include "ggml.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string>

namespace amp_train {

inline thread_local std::string g_last_error;

inline amp_status_t set_err(amp_status_t code, const char * fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    g_last_error = buf;
    return code;
}

inline void clear_err() {
    g_last_error.clear();
}

inline size_t dtype_nbytes(amp_dtype_t dt) {
    switch (dt) {
        case AMP_DTYPE_F32:  return 4;
        case AMP_DTYPE_F16:  return 2;
        case AMP_DTYPE_BF16: return 2;
        case AMP_DTYPE_F64:  return 8;
    }
    return 0;
}

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t) ((u >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    u += rounding_bias;
    return (uint16_t) (u >> 16);
}

inline float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16_rn(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7FFFFFFFu;
    if (absx > 0x7F800000u) {
        return (uint16_t) (sign | 0x7E00u | ((absx >> 13) & 0x03FFu) | 1u);
    }
    if (absx >= 0x477FF000u) {
        return (uint16_t) (sign | 0x7C00u);
    }
    if (absx < 0x38800000u) {
        if (absx < 0x33000000u) {
            return (uint16_t) sign;
        }
        const uint32_t shift = 125u - (absx >> 23);
        const uint32_t mant = 0x00800000u | (absx & 0x007FFFFFu);
        uint32_t res = mant >> (shift + 1);
        const uint32_t rem = mant & ((1u << (shift + 1)) - 1u);
        const uint32_t half = 1u << shift;
        if (rem > half || (rem == half && (res & 1u))) {
            ++res;
        }
        return (uint16_t) (sign | res);
    }
    uint32_t exp = ((absx >> 23) - 112u) << 10;
    uint32_t mant = (absx >> 13) & 0x03FFu;
    const uint32_t rem = absx & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
        ++mant;
        if (mant == 0x0400u) {
            mant = 0;
            exp += 0x0400u;
        }
    }
    return (uint16_t) (sign | exp | mant);
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t x = 0;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            int e = -1;
            do { ++e; mant <<= 1; } while ((mant & 0x400u) == 0);
            x = sign | ((uint32_t) (127 - 15 - e) << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

inline bool is_ai_plus_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_AIT2:
        case GGML_TYPE_AIT3:
        case GGML_TYPE_AIT4:
        case GGML_TYPE_AIT2P:
        case GGML_TYPE_AIT5_U:
        case GGML_TYPE_AIT2_U:
        case GGML_TYPE_AIT3_U:
        case GGML_TYPE_AIT4_U:
        case GGML_TYPE_AIT2P_U:
        case GGML_TYPE_AIF25_U:
        case GGML_TYPE_AIT2_U2:
        case GGML_TYPE_AIT3_U2:
        case GGML_TYPE_AIT4_U2:
        case GGML_TYPE_AIF25_U2:
        case GGML_TYPE_AIF175_U2:
        case GGML_TYPE_AIF25_U2_512:
        case GGML_TYPE_AIT2_U2_512:
        case GGML_TYPE_AIT3_U2_512:
        case GGML_TYPE_AIT4_U2_512:
        case GGML_TYPE_AI65NL:
        case GGML_TYPE_AI8H:
        case GGML_TYPE_AIF25_V3:
        case GGML_TYPE_AIF25_V3_128:
        case GGML_TYPE_AIF35_V3:
        case GGML_TYPE_AIF35_V3_128:
            return true;
        default:
            return false;
    }
}

// Explicit non-rotated standard GGUF allowlist (rejects rotated/runtime KV and external-side formats).
inline bool is_standard_allowed_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4:
            return true;
        default:
            return false;
    }
}

inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

// Validates geometry + bounds for a 2D slice (or 3D slice_idx) before dequantizing.
amp_status_t validate_slice_and_rows(
    int32_t ggml_type,
    size_t  base_nbytes,
    int64_t K,
    int64_t M,
    int64_t slice_idx,
    int64_t row_start,
    int64_t row_count,
    size_t * out_slice_bytes);

} // namespace amp_train
