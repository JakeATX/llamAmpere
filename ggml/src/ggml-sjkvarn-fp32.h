#pragma once

// Arithmetic of the scalar 4/4 records of heads of 128 and 256 channels, in float: same method, layout and readers as before (balance() and seal_group() in
// ggml-sjkvarn.h, sums and logarithms in double), another rounding of the scales. Doubles run at 1/64 of the float rate on a GeForce card. This is the
// reference; amp-sj-seal.cu writes the same bytes, so every step below is one IEEE operation in a fixed order.
//
// A scale is the standard deviation of its row or column after the other axis has been divided out, between exp(-0.3) and exp(10). The old scale of the axis
// at hand cancels out of the logarithmic update, so it is not needed.
// GGML_OP_SJKVARN_SEAL takes seal_group_op() below; ggml_sj_kvarn::seal_group itself is as before.
// On by default; GGML_SJKVARN_SEAL_FP32=0: the double path and its records.

#include "ggml-defaults.h"
#include "ggml-sjkvarn.h"

namespace ggml_sj_kvarn {
namespace fp32 {

constexpr int   TOKENS = 128;                  // of a record
constexpr int   LANES  = 32;
constexpr int   GROUP  = 16;                   // tokens summed in order
constexpr float S_MIN  = 0x1.7b4c86p-1f;       // exp(-0.3)
constexpr float S_MAX  = 0x1.5829dcp+14f;      // exp(10)

inline bool on() {
    static const bool r = [] { const char * e = getenv("GGML_SJKVARN_SEAL_FP32"); return e && *e ? atoi(e) != 0 : !ggml_defaults_legacy(); }();
    return r;
}

inline bool fits(const int D, const int G, const int bits_k, const int bits_v) {
    return on() && (D == 128 || D == 256) && G == TOKENS && bits_k == 4 && bits_v == 4 && scalar_clip::factors()[0] == 1.0f && scalar_clip::factors()[1] == 1.0f;
}

SJKVARN_HD inline float sqrt_rn(const float a) {
#if defined(__CUDA_ARCH__)
    return __fsqrt_rn(a);
#else
    return sqrtf(a);
#endif
}

SJKVARN_HD inline float fma_rn(const float a, const float b, const float c) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

// scale of n values from the sum of their squared distances from the mean
SJKVARN_HD inline float scale(const float m2, const int n) {
    return fminf(fmaxf(sqrt_rn(div_rn(fmaxf(m2, 0.0f), (float) (n - 1))), S_MIN), S_MAX);
}

SJKVARN_HD inline float step(const float lo, const float hi) {
    return fmaxf(div_rn(sub_rn(hi, lo), 15.0f), 1e-10f);
}

SJKVARN_HD inline uint32_t code(const float x, const float lo, const float inv_step) {
    return (uint32_t) fminf(fmaxf(rintf(mul_rn(sub_rn(x, lo), inv_step)), 0.0f), 15.0f);
}

// neighbours first: ((x0 + x1) + (x2 + x3)) + ...
inline float pairs(const float * x, const int n) {
    float y[LANES];
    std::copy(x, x + n, y);
    for (int w = 1; w < n; w <<= 1) {
        for (int i = 0; i < n; i += 2*w) {
            y[i] = add_rn(y[i], y[i + w]);
        }
    }
    return y[0];
}

struct scales {
    float s[256], inv[256];
    void set(const int i, const float v) {
        s[i]   = v;
        inv[i] = div_rn(1.0f, v);
    }
};

// Scales of the tokens: lane l owns the channels 128*h + 4*l + j in the order (h, j)
inline void token_pass(const float * m, const int D, const scales & ch, scales & tok) {
    for (int t = 0; t < TOKENS; ++t) {
        float x[LANES][8], p[LANES];
        const int n = D/LANES;
        for (int l = 0; l < LANES; ++l) {
            p[l] = 0.0f;
            for (int i = 0; i < n; ++i) {
                const int d = 128*(i/4) + 4*l + i % 4;
                x[l][i] = mul_rn(m[(size_t) t*D + d], ch.inv[d]);
                p[l]    = add_rn(p[l], x[l][i]);
            }
        }
        const float mean = mul_rn(pairs(p, LANES), 1.0f/D);
        for (int l = 0; l < LANES; ++l) {
            p[l] = 0.0f;
            for (int i = 0; i < n; ++i) {
                const float d = sub_rn(x[l][i], mean);
                p[l] = fma_rn(d, d, p[l]);
            }
        }
        tok.set(t, scale(pairs(p, LANES), D));
    }
}

// Scales of the channels: distances from the value of the first token, 16 tokens in order, then the groups in pairs
inline void channel_pass(const float * m, const int D, const scales & tok, scales & ch) {
    constexpr int NG = TOKENS/GROUP;
    for (int d = 0; d < D; ++d) {
        const float x0 = mul_rn(m[d], tok.inv[0]);
        float s[NG], q[NG];
        for (int g = 0; g < NG; ++g) {
            s[g] = q[g] = 0.0f;
            for (int i = 0; i < GROUP; ++i) {
                const int   t = GROUP*g + i;
                const float x = sub_rn(mul_rn(m[(size_t) t*D + d], tok.inv[t]), x0);
                s[g] = add_rn(s[g], x);
                q[g] = fma_rn(x, x, q[g]);
            }
        }
        const float a = pairs(s, NG);
        ch.set(d, scale(sub_rn(pairs(q, NG), mul_rn(mul_rn(a, a), 1.0f/TOKENS)), TOKENS));
    }
}

// Seal the K (is_V false) or V of one head: src[t*row_stride + d], the rotated values
inline void seal_half(const ggml_fp16_t * src, const size_t row_stride, const layout & l, const int iters, const bool is_V, uint8_t * rec) {
    const int D = l.D;
    std::vector<float> m((size_t) D*TOKENS);
    for (int t = 0; t < TOKENS; ++t) {
        for (int d = 0; d < D; ++d) {
            m[(size_t) t*D + d] = GGML_FP16_TO_FP32(src[t*row_stride + d]);
        }
    }
    scales ch, tok;
    for (int i = 0; i < 256; ++i) {
        ch.set(i, 1.0f);
        tok.set(i, 1.0f);
    }
    for (int it = 0; it < iters; ++it) { // columns first: the tokens of K, the channels of V
        if (is_V) {
            channel_pass(m.data(), D, tok, ch);
            token_pass(m.data(), D, ch, tok);
        } else {
            token_pass(m.data(), D, ch, tok);
            channel_pass(m.data(), D, tok, ch);
        }
    }
    const scales & col = is_V ? ch : tok;
    const scales & row = is_V ? tok : ch;
    const int R = is_V ? TOKENS : D, C = is_V ? D : TOKENS;
    for (int r = 0; r < R; ++r) {
        const auto x = [&](const int c) { return mul_rn(mul_rn(is_V ? m[(size_t) r*D + c] : m[(size_t) c*D + r], col.inv[c]), row.inv[r]); };
        float lo = x(0), hi = lo;
        for (int c = 1; c < C; ++c) {
            lo = fminf(lo, x(c));
            hi = fmaxf(hi, x(c));
        }
        lo = add_rn(lo, 0.0f); // no negative zero
        const float st  = step(lo, hi);
        const float inv = div_rn(1.0f, st);
        const int   ri  = is_V ? r : k_ch_idx(r, D, TOKENS, 4);
        put_half(rec, (is_V ? l.v_scale : l.k_scale) + 2*ri, mul_rn(row.s[r], st));
        put_half(rec, (is_V ? l.v_zero  : l.k_zero)  + 2*ri, mul_rn(row.s[r], lo));
        for (int c = 0; c < C; ++c) {
            pack_code(rec + (is_V ? l.v_payload : l.k_payload), code_bit(is_V ? r : c, is_V ? c : r, is_V, D, TOKENS, 4), 4, code(x(c), lo, inv));
        }
    }
    for (int c = 0; c < C; ++c) {
        put_half(rec, is_V ? l.v_ch + 2*v_ch_idx(c, D, TOKENS, 4) : l.k_tok + 2*c, col.s[c]);
    }
}

inline void seal_group(const ggml_fp16_t * K, const ggml_fp16_t * V, const size_t row_stride, const layout & l, const int iters, uint8_t * rec) {
    memset(rec, 0, l.bytes);
    seal_half(K, row_stride, l, iters, false, rec);
    seal_half(V, row_stride, l, iters, true,  rec);
}

} // namespace fp32

// the record of one (head, group) as GGML_OP_SJKVARN_SEAL writes it on every backend
inline void seal_group_op(const ggml_fp16_t * K, const ggml_fp16_t * V, const size_t row_stride, const layout & l, const int iters, uint8_t * rec, const bool trellis_body = false) {
    if (!trellis_body && fp32::fits(l.D, l.G, l.bits_k, l.bits_v)) {
        fp32::seal_group(K, V, row_stride, l, iters, rec);
    } else {
        seal_group(K, V, row_stride, l, iters, rec, trellis_body);
    }
}

} // namespace ggml_sj_kvarn
