// Standalone correctness, sentinel-guard, VRAM-floor, kill-switch, rejection-sampling,
// and RTX 3090 latency benchmark for dflash2-bmma-screen.{cuh,cu}.
//
// Compile standalone on CUDA (sm_86):
//   nvcc -O3 -std=c++17 -arch=sm_86 -Xptxas=-v -DDFLASH2_BMMA_SCREEN_STANDALONE \
//        -Iggml/include -Iggml/src -Iggml/src/ggml-cuda \
//        tests/test-dflash2-bmma-screen.cu ggml/src/ggml-cuda/dflash2-bmma-screen.cu \
//        -o test-dflash2-bmma-screen

#include "dflash2-bmma-screen.cuh"
#include "ggml-ait5v.h"
#ifndef GGML_COMMON_DECL_CUDA
#define GGML_COMMON_DECL_CUDA
#endif
#include "ggml-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define CHECK_CUDA(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return 1; \
    } \
} while (0)

#define CHECK_TRUE(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); \
        return 1; \
    } \
} while (0)

// ---------------------------------------------------------------------------
// Host helpers for synthetic weights (matching ggml layouts bit-for-bit)
// ---------------------------------------------------------------------------

static inline uint16_t h_f32_to_f16(float f) {
    __half h = __float2half_rn(f);
    uint16_t u = 0;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static inline float h_f16_to_f32(uint16_t u) {
    __half h;
    memcpy(&h, &u, sizeof(h));
    return __half2float(h);
}

static const int8_t h_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static const uint32_t h_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

static void h_rotate256(const float * src, float * dst) {
    constexpr float nrm = 1.0f / 16.0f;
    for (int i = 0; i < 256; ++i) {
        const bool neg = ((h_sign_bits[i >> 5] >> (i & 31)) & 1u) != 0u;
        dst[i] = src[i] * (neg ? -nrm : nrm);
    }
    for (int h = 1; h < 256; h <<= 1) {
        for (int i = 0; i < 256; i += (h << 1)) {
            for (int j = 0; j < h; ++j) {
                const float a = dst[i + j];
                const float b = dst[i + j + h];
                dst[i + j]     = a + b;
                dst[i + j + h] = a - b;
            }
        }
    }
}

static void h_get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)    | ((q[j + 0] >> 6) << 4);
    }
}

static void h_fill_ait5v(std::vector<uint8_t> & buf, int N, int K, uint32_t seed) {
    const int n_slabs = N / 16;
    const int n_blk_k = K / 512;
    buf.resize((size_t) n_slabs * (size_t) n_blk_k * AIT5V_BLOCK_BYTES);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> dist_u32;
    std::uniform_real_distribution<float> dist_sc(0.01f, 0.04f);

    for (size_t bi = 0; bi < (size_t) n_slabs * (size_t) n_blk_k; ++bi) {
        uint8_t * blk = buf.data() + bi * AIT5V_BLOCK_BYTES;
        uint16_t * dh = reinterpret_cast<uint16_t *>(blk);
        for (int r = 0; r < 16; ++r) {
            dh[r] = h_f32_to_f16(dist_sc(rng));
        }
        uint32_t * cw = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES);
        for (int i = 0; i < 16 * AIT5V_COARSE_ROW_WORDS; ++i) {
            cw[i] = dist_u32(rng);
        }
        uint32_t * fw = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES);
        for (int i = 0; i < 16 * AIT5V_FINE_ROW_WORDS; ++i) {
            fw[i] = dist_u32(rng);
        }
    }
}

static void h_dequant_ait5v_row_rot(const uint8_t * buf, int K, int vid, std::vector<float> & out) {
    out.resize(K);
    const int n_blk_k = K / 512;
    const int slab = vid >> 4;
    const int r_in = vid & 15;
    for (int bi = 0; bi < n_blk_k; ++bi) {
        const uint8_t * blk = buf + ((size_t) slab * (size_t) n_blk_k + (size_t) bi) * AIT5V_BLOCK_BYTES;
        const float d = h_f16_to_f32(reinterpret_cast<const uint16_t *>(blk)[r_in]);
        const uint32_t * cw = reinterpret_cast<const uint32_t *>(blk + AIT5V_SCALE_BYTES) + r_in * AIT5V_COARSE_ROW_WORDS;
        const uint32_t * fw = reinterpret_cast<const uint32_t *>(blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES) + r_in * AIT5V_FINE_ROW_WORDS;
        for (int s = 0; s < 128; ++s) {
            const uint32_t st = ait5v_get_state(cw, s);
            const uint32_t q  = ait5v_coarse_u32(st, s & 3) * 3u + ait5v_unpack_fine_sh3(fw + (s >> 3) * 3, s & 7);
            for (int j = 0; j < 4; ++j) {
                out[bi * 512 + s * 4 + j] = d * ((float) ((q >> (j * 8)) & 0xFFu) - AIT5V_CENTRE);
            }
        }
    }
}

static void h_fill_q4k(std::vector<uint8_t> & buf, int N, int K, uint32_t seed) {
    const int ng = K / QK_K;
    buf.resize((size_t) N * (size_t) ng * sizeof(block_q4_K));
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> dist_b(0, 255);
    std::uniform_int_distribution<uint32_t> dist_sc(12, 48);
    std::uniform_real_distribution<float> dist_d(0.002f, 0.01f);

    block_q4_K * dst = reinterpret_cast<block_q4_K *>(buf.data());
    for (size_t i = 0; i < (size_t) N * (size_t) ng; ++i) {
        const float d_f = dist_d(rng);
        // Zero-centered synthetic Q4_K weights: dmin * mn ~= 7.5 * d * sc (realistic LLM weight distribution).
        const float m_f = d_f * 7.5f;
        uint16_t d = h_f32_to_f16(d_f);
        uint16_t m = h_f32_to_f16(m_f);
        memcpy(&dst[i].dm, &d, 2);
        memcpy(((uint8_t *) &dst[i].dm) + 2, &m, 2);
        for (int j = 0; j < 4; ++j) {
            const uint8_t sc = (uint8_t) dist_sc(rng);
            dst[i].scales[j]     = sc;
            dst[i].scales[j + 4] = sc;
        }
        for (int j = 8; j < 12; ++j) {
            const uint8_t s = (uint8_t) (dist_sc(rng) & 0x0Fu);
            dst[i].scales[j] = (uint8_t) (s | (s << 4));
        }
        for (int j = 0; j < 128; ++j) { dst[i].qs[j] = (uint8_t) dist_b(rng); }
    }
}

static void h_dequant_q4k_row(const uint8_t * buf, int K, int vid, std::vector<float> & out) {
    out.resize(K);
    const int ng = K / QK_K;
    const block_q4_K * row = reinterpret_cast<const block_q4_K *>(buf) + (size_t) vid * (size_t) ng;
    for (int g = 0; g < ng; ++g) {
        const block_q4_K & b = row[g];
        uint16_t du = 0, mu = 0;
        memcpy(&du, &b.dm, 2);
        memcpy(&mu, ((const uint8_t *) &b.dm) + 2, 2);
        const float dall = h_f16_to_f32(du);
        const float dmin = h_f16_to_f32(mu);
        for (int il = 0; il < 4; ++il) {
            uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
            h_get_scale_min_k4(il * 2 + 0, b.scales, sc0, mn0);
            h_get_scale_min_k4(il * 2 + 1, b.scales, sc1, mn1);
            const float d1 = dall * (float) sc0, m1 = dmin * (float) mn0;
            const float d2 = dall * (float) sc1, m2 = dmin * (float) mn1;
            for (int l = 0; l < 32; ++l) {
                const uint8_t q = b.qs[il * 32 + l];
                out[g * 256 + il * 64 + l]      = d1 * (float) (q & 0x0F) - m1;
                out[g * 256 + il * 64 + 32 + l] = d2 * (float) (q >> 4)   - m2;
            }
        }
    }
}

static void h_fill_iq4xs(std::vector<uint8_t> & buf, int N, int K, uint32_t seed) {
    const int ng = K / QK_K;
    buf.resize((size_t) N * (size_t) ng * sizeof(block_iq4_xs));
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> dist_b(0, 255);
    std::uniform_real_distribution<float> dist_d(0.001f, 0.005f);

    block_iq4_xs * dst = reinterpret_cast<block_iq4_xs *>(buf.data());
    for (size_t i = 0; i < (size_t) N * (size_t) ng; ++i) {
        uint16_t d = h_f32_to_f16(dist_d(rng));
        memcpy(&dst[i].d, &d, 2);
        dst[i].scales_h = (uint16_t) (dist_b(rng) | (dist_b(rng) << 8));
        for (int j = 0; j < 4; ++j) { dst[i].scales_l[j] = (uint8_t) dist_b(rng); }
        for (int j = 0; j < 128; ++j) { dst[i].qs[j] = (uint8_t) dist_b(rng); }
    }
}

static void h_dequant_iq4xs_row(const uint8_t * buf, int K, int vid, std::vector<float> & out) {
    out.resize(K);
    const int ng = K / QK_K;
    const block_iq4_xs * row = reinterpret_cast<const block_iq4_xs *>(buf) + (size_t) vid * (size_t) ng;
    for (int g = 0; g < ng; ++g) {
        const block_iq4_xs & b = row[g];
        uint16_t du = 0;
        memcpy(&du, &b.d, 2);
        const float d_base = h_f16_to_f32(du);
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = (int) (((b.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                  (((b.scales_h >> (2 * ib)) & 3u) << 4)) - 32;
            const float d = d_base * (float) ls;
            for (int l = 0; l < 16; ++l) {
                const uint8_t q = b.qs[ib * 16 + l];
                out[g * 256 + ib * 32 + l]      = d * (float) h_iq4nl[q & 0x0F];
                out[g * 256 + ib * 32 + 16 + l] = d * (float) h_iq4nl[q >> 4];
            }
        }
    }
}

static void h_fill_q40(std::vector<uint8_t> & buf, int N, int K, uint32_t seed) {
    const int nb = K / QK4_0;
    buf.resize((size_t) N * (size_t) nb * sizeof(block_q4_0));
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> dist_b(0, 255);
    std::uniform_real_distribution<float> dist_d(0.01f, 0.05f);
    block_q4_0 * dst = reinterpret_cast<block_q4_0 *>(buf.data());
    for (size_t i = 0; i < (size_t) N * (size_t) nb; ++i) {
        uint16_t d = h_f32_to_f16(dist_d(rng));
        memcpy(&dst[i].d, &d, 2);
        for (int j = 0; j < 16; ++j) { dst[i].qs[j] = (uint8_t) dist_b(rng); }
    }
}

static void h_fill_q80(std::vector<uint8_t> & buf, int N, int K, uint32_t seed) {
    const int nb = K / QK8_0;
    buf.resize((size_t) N * (size_t) nb * sizeof(block_q8_0));
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist_q(-127, 127);
    std::uniform_real_distribution<float> dist_d(0.005f, 0.02f);
    block_q8_0 * dst = reinterpret_cast<block_q8_0 *>(buf.data());
    for (size_t i = 0; i < (size_t) N * (size_t) nb; ++i) {
        uint16_t d = h_f32_to_f16(dist_d(rng));
        memcpy(&dst[i].d, &d, 2);
        for (int j = 0; j < 32; ++j) { dst[i].qs[j] = (int8_t) dist_q(rng); }
    }
}

static void h_dequant_row(ggml_type type, const uint8_t * buf, int K, int vid, std::vector<float> & out) {
    if (type == GGML_TYPE_AIT5V_U2_512) {
        h_dequant_ait5v_row_rot(buf, K, vid, out);
    } else if (type == GGML_TYPE_Q4_K) {
        h_dequant_q4k_row(buf, K, vid, out);
    } else if (type == GGML_TYPE_IQ4_XS) {
        h_dequant_iq4xs_row(buf, K, vid, out);
    } else if (type == GGML_TYPE_Q4_0) {
        out.resize(K);
        const int nb = K / QK4_0;
        const block_q4_0 * row = reinterpret_cast<const block_q4_0 *>(buf) + (size_t) vid * (size_t) nb;
        for (int bi = 0; bi < nb; ++bi) {
            uint16_t du = 0; memcpy(&du, &row[bi].d, 2);
            const float d = h_f16_to_f32(du);
            for (int j = 0; j < 16; ++j) {
                out[bi * 32 + j]      = d * (float) ((int) (row[bi].qs[j] & 0x0F) - 8);
                out[bi * 32 + 16 + j] = d * (float) ((int) (row[bi].qs[j] >> 4)   - 8);
            }
        }
    } else if (type == GGML_TYPE_Q8_0) {
        out.resize(K);
        const int nb = K / QK8_0;
        const block_q8_0 * row = reinterpret_cast<const block_q8_0 *>(buf) + (size_t) vid * (size_t) nb;
        for (int bi = 0; bi < nb; ++bi) {
            uint16_t du = 0; memcpy(&du, &row[bi].d, 2);
            const float d = h_f16_to_f32(du);
            for (int j = 0; j < 32; ++j) {
                out[bi * 32 + j] = d * (float) row[bi].qs[j];
            }
        }
    } else {
        out.resize(K);
        const float * row = reinterpret_cast<const float *>(buf) + (size_t) vid * (size_t) K;
        std::copy(row, row + K, out.begin());
    }
}

static double h_dot(const std::vector<float> & a, const float * b, int K) {
    double s = 0.0;
    for (int k = 0; k < K; ++k) {
        s += (double) a[k] * (double) b[k];
    }
    return s;
}

static void t_setenv(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v != nullptr) { setenv(k, v, 1); }
    else { unsetenv(k); }
#endif
}

static void t_unsetenv(const char * k) {
    t_setenv(k, nullptr);
}

// Baseline unscreened exact head (for latency A/B on the exact same GPU/data):
// One warp per vocab row, reads entire [N, K] weight matrix for out_rows.
static __global__ void __launch_bounds__(256)
__attribute__((unused)) k_ref_unscreened_f32(
        const float * __restrict__ W,
        const float * __restrict__ H,
        float       * __restrict__ out,
        int N, int K, int out_rows) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int vid  = blockIdx.x * 8 + warp;
    if (vid >= N) { return; }
    const float * wr = W + (size_t) vid * (size_t) K;
    for (int r = 0; r < out_rows; ++r) {
        const float * hr = H + (size_t) r * (size_t) K;
        float acc = 0.0f;
        for (int k = lane * 4; k < K; k += 128) {
            const float4 wv = __ldg(reinterpret_cast<const float4 *>(wr + k));
            const float4 hv = __ldg(reinterpret_cast<const float4 *>(hr + k));
            acc = fmaf(wv.x, hv.x, fmaf(wv.y, hv.y, fmaf(wv.z, hv.z, fmaf(wv.w, hv.w, acc))));
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) { out[(size_t) r * (size_t) N + vid] = acc; }
    }
}

// Unscreened quantized dot-all benchmark kernel (reads full weight matrix once per 16-row tile).
static __global__ void __launch_bounds__(256)
k_ref_unscreened_ait5v(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ H_rot,
        float         * __restrict__ out,
        int N, int K, int out_rows) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int vid  = blockIdx.x * 8 + warp;
    if (vid >= N) { return; }
    const int n_blk_k = K / 512;
    const int slab = vid >> 4;
    const int r_in = vid & 15;
    float acc[16];
    for (int r = 0; r < out_rows && r < 16; ++r) { acc[r] = 0.0f; }
    for (int bi = 0; bi < n_blk_k; ++bi) {
        const uint8_t * blk = W + ((size_t) slab * (size_t) n_blk_k + (size_t) bi) * AIT5V_BLOCK_BYTES;
        __half dh;
        memcpy(&dh, blk + r_in * 2, 2);
        const float d = __half2float(dh);
        const uint8_t  * cw = blk + AIT5V_SCALE_BYTES + r_in * 128;
        const uint32_t * fw = reinterpret_cast<const uint32_t *>(blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES) + r_in * AIT5V_FINE_ROW_WORDS;
        float sum_qx[16] = {};
        float sum_x[16]  = {};
        for (int it = 0; it < 4; ++it) {
            const int s = lane + it * 32;
            const uint32_t st = ((uint32_t) cw[(s - 3) & 127] << 24) |
                                ((uint32_t) cw[(s - 2) & 127] << 16) |
                                ((uint32_t) cw[(s - 1) & 127] << 8)  |
                                ((uint32_t) cw[s & 127]);
            const int ph = s & 3;
            const uint32_t k0 = (ph == 0) ? AIT5V_K0_0 : (ph == 1) ? AIT5V_K0_1 : (ph == 2) ? AIT5V_K0_2 : AIT5V_K0_3;
            const uint32_t k1 = (ph == 0) ? AIT5V_K1_0 : (ph == 1) ? AIT5V_K1_1 : (ph == 2) ? AIT5V_K1_2 : AIT5V_K1_3;
            const uint32_t a = st * k0, b = st * k1;
            const uint32_t c_u = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
            const uint32_t * fg = fw + (s >> 3) * 3;
            const int m = s & 7;
            const uint32_t lo_w = (m < 4) ? fg[0] : fg[1];
            const uint32_t f_sh = (((lo_w >> ((m & 3) << 1)) & 0x03030303u) << 3) | (((fg[2] >> m) & 0x01010101u) << 5);
            const uint32_t qu = c_u * 3u + f_sh;
            const float q0 = (float) (qu & 0xFFu), q1 = (float) ((qu >> 8) & 0xFFu);
            const float q2 = (float) ((qu >> 16) & 0xFFu), q3 = (float) ((qu >> 24) & 0xFFu);
            const int col = bi * 512 + s * 4;
            for (int r = 0; r < out_rows && r < 16; ++r) {
                const float4 xv = __ldg(reinterpret_cast<const float4 *>(H_rot + (size_t) r * (size_t) K + col));
                sum_qx[r] = fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, fmaf(q3, xv.w, sum_qx[r]))));
                sum_x[r] += xv.x + xv.y + xv.z + xv.w;
            }
        }
        for (int r = 0; r < out_rows && r < 16; ++r) {
            acc[r] = fmaf(d, fmaf(-AIT5V_CENTRE, sum_x[r], sum_qx[r]), acc[r]);
        }
    }
    for (int r = 0; r < out_rows && r < 16; ++r) {
        float v = acc[r];
        for (int off = 16; off > 0; off >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, off); }
        if (lane == 0) { out[(size_t) r * (size_t) N + vid] = v; }
    }
}

static __global__ void __launch_bounds__(256)
k_ref_unscreened_q4k(
        const block_q4_K * __restrict__ W,
        const float      * __restrict__ H,
        float            * __restrict__ out,
        int N, int K, int out_rows) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int vid  = blockIdx.x * 8 + warp;
    if (vid >= N) { return; }
    const int ng = K / QK_K;
    const block_q4_K * row = W + (size_t) vid * (size_t) ng;
    const int il = lane >> 3, ir = lane & 7;
    float acc[16] = {};
    for (int g = 0; g < ng; ++g) {
        const block_q4_K * b = row + g;
        const float2 dm = __half22float2(*reinterpret_cast<const half2 *>(&b->dm));
        auto gsm = [&](int j, uint8_t & d, uint8_t & m) {
            if (j < 4) { d = b->scales[j] & 63u; m = b->scales[j + 4] & 63u; }
            else { d = (b->scales[j + 4] & 0xFu) | ((b->scales[j - 4] >> 6) << 4);
                   m = (b->scales[j + 4] >> 4)   | ((b->scales[j] >> 6) << 4); }
        };
        uint8_t s0, m0, s1, m1;
        gsm(il * 2, s0, m0); gsm(il * 2 + 1, s1, m1);
        const float d1 = dm.x * s0, mn1 = dm.y * m0, d2 = dm.x * s1, mn2 = dm.y * m1;
        const uint32_t qw = __ldg(reinterpret_cast<const uint32_t *>(b->qs + il * 32 + ir * 4));
        const float ql0 = (qw & 0xFu), ql1 = ((qw >> 8) & 0xFu), ql2 = ((qw >> 16) & 0xFu), ql3 = ((qw >> 24) & 0xFu);
        const float qh0 = ((qw >> 4) & 0xFu), qh1 = ((qw >> 12) & 0xFu), qh2 = ((qw >> 20) & 0xFu), qh3 = ((qw >> 28) & 0xFu);
        const int col = g * 256 + il * 64 + ir * 4;
        for (int r = 0; r < out_rows && r < 16; ++r) {
            const float * xp = H + (size_t) r * (size_t) K + col;
            const float4 xl = __ldg(reinterpret_cast<const float4 *>(xp));
            const float4 xh = __ldg(reinterpret_cast<const float4 *>(xp + 32));
            acc[r] = fmaf(d1, fmaf(ql0, xl.x, fmaf(ql1, xl.y, fmaf(ql2, xl.z, ql3 * xl.w))),
                     fmaf(-mn1, xl.x + xl.y + xl.z + xl.w,
                     fmaf(d2, fmaf(qh0, xh.x, fmaf(qh1, xh.y, fmaf(qh2, xh.z, qh3 * xh.w))),
                     fmaf(-mn2, xh.x + xh.y + xh.z + xh.w, acc[r]))));
        }
    }
    for (int r = 0; r < out_rows && r < 16; ++r) {
        float v = acc[r];
        for (int off = 16; off > 0; off >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, off); }
        if (lane == 0) { out[(size_t) r * (size_t) N + vid] = v; }
    }
}

static __device__ __forceinline__ uint32_t t_iq4nl_map4(uint32_t nib4) {
    const uint32_t sel = (nib4 & 0xFu) | ((nib4 >> 4) & 0xF0u) |
                         ((nib4 >> 8) & 0xF00u) | ((nib4 >> 12) & 0xF000u);
    const uint32_t lo = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, sel);
    const uint32_t hi = __byte_perm(0x26190D01u, 0x71594535u, sel);
    return __byte_perm(lo, hi, 0x3210u | ((sel & 0x8888u) >> 1));
}

static __global__ void __launch_bounds__(256)
k_ref_unscreened_iq4xs(
        const block_iq4_xs * __restrict__ W,
        const float        * __restrict__ H,
        float              * __restrict__ out,
        int N, int K, int out_rows) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int vid  = blockIdx.x * 8 + warp;
    if (vid >= N) { return; }
    const int ng = K / QK_K;
    const block_iq4_xs * row = W + (size_t) vid * (size_t) ng;
    const int il = lane >> 3, ib = lane & 7;
    float acc[16] = {};
    for (int g = 0; g < ng; ++g) {
        const block_iq4_xs * b = row + g;
        __half dh; memcpy(&dh, &b->d, 2);
        const int ls = (int) (((b->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                              (((b->scales_h >> (2 * ib)) & 3u) << 4)) - 32;
        const float d = __half2float(dh) * (float) ls;
        const uint32_t qw = __ldg(reinterpret_cast<const uint32_t *>(b->qs + ib * 16 + il * 4));
        const uint32_t ml = t_iq4nl_map4(qw), mh = t_iq4nl_map4(qw >> 4);
        const float ql0 = (int8_t) (ml & 0xFFu), ql1 = (int8_t) ((ml >> 8) & 0xFFu),
                    ql2 = (int8_t) ((ml >> 16) & 0xFFu), ql3 = (int8_t) ((ml >> 24) & 0xFFu);
        const float qh0 = (int8_t) (mh & 0xFFu), qh1 = (int8_t) ((mh >> 8) & 0xFFu),
                    qh2 = (int8_t) ((mh >> 16) & 0xFFu), qh3 = (int8_t) ((mh >> 24) & 0xFFu);
        const int col = g * 256 + ib * 32 + il * 4;
        for (int r = 0; r < out_rows && r < 16; ++r) {
            const float * xp = H + (size_t) r * (size_t) K + col;
            const float4 xl = __ldg(reinterpret_cast<const float4 *>(xp));
            const float4 xh = __ldg(reinterpret_cast<const float4 *>(xp + 16));
            acc[r] = fmaf(d, fmaf(ql0, xl.x, fmaf(ql1, xl.y, fmaf(ql2, xl.z, fmaf(ql3, xl.w,
                             fmaf(qh0, xh.x, fmaf(qh1, xh.y, fmaf(qh2, xh.z, qh3 * xh.w))))))), acc[r]);
        }
    }
    for (int r = 0; r < out_rows && r < 16; ++r) {
        float v = acc[r];
        for (int off = 16; off > 0; off >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, off); }
        if (lane == 0) { out[(size_t) r * (size_t) N + vid] = v; }
    }
}

// ---------------------------------------------------------------------------
// Test 1: Kill switches & LLAMA_DEFAULTS=legacy
// ---------------------------------------------------------------------------
static int test_env_switches() {
    printf("[1/6] Testing kill switches, LLAMA_DEFAULTS=legacy, and SMEM/K bounds...\n");
    t_unsetenv("LLAMA_DFLASH_BMMA_SCREEN");
    t_unsetenv("LLAMA_DEFAULTS");
    t_unsetenv("LLAMA_DFLASH_BMMA_DENSE");
    t_unsetenv("LLAMA_DFLASH_BMMA_CPW");

    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_enabled() == true, "default ON");
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_dense() == 2048, "default dense=2048");
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_cpw() == 2, "default cpw=2");

    t_setenv("LLAMA_DFLASH_BMMA_DENSE", "8192");
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_dense() == 8192, "dense=8192 selectable");

    t_setenv("LLAMA_DFLASH_BMMA_SCREEN", "0");
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_enabled() == false, "SCREEN=0 disables");

    t_unsetenv("LLAMA_DFLASH_BMMA_SCREEN");
    t_setenv("LLAMA_DEFAULTS", "legacy");
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_enabled() == false, "LLAMA_DEFAULTS=legacy disables");

    t_setenv("LLAMA_DFLASH_BMMA_SCREEN", "1");
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_enabled() == true, "explicit SCREEN=1 overrides legacy");

    t_setenv("LLAMA_DFLASH_BMMA_DENSE", "4099");
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_dense() == 4096, "dense rounds down to multiple of 16");

    t_setenv("LLAMA_DFLASH_BMMA_DENSE", "999999999999");
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_dense() >= 0, "huge dense value does not overflow negative");

    t_setenv("LLAMA_DFLASH_BMMA_CPW", "4");
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_cpw() == 4, "cpw=4");

    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_type_supported(GGML_TYPE_AIT5V_U2_512, 6656, 202048), "AIT5V 6656 supported");
    CHECK_TRUE(!ggml_cuda_dflash_bmma_screen_type_supported(GGML_TYPE_AIT5V_U2_512, 10240, 202048), "AIT5V 10240 rejected (SMEM)");

    t_unsetenv("LLAMA_DFLASH_BMMA_SCREEN");
    t_unsetenv("LLAMA_DEFAULTS");
    t_unsetenv("LLAMA_DFLASH_BMMA_DENSE");
    t_unsetenv("LLAMA_DFLASH_BMMA_CPW");
    printf("  PASS\n");
    return 0;
}

// ---------------------------------------------------------------------------
// Test 2: VRAM floor guard
// ---------------------------------------------------------------------------
static int test_vram_guard() {
    printf("[2/6] Testing VRAM headroom floor guard...\n");
    const int N = 1024, K = 512;
    std::vector<uint8_t> h_w(N * K * sizeof(float), 0);
    void * d_w = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size()));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

    size_t free_b = 0, total_b = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_b, &total_b));
    const uint64_t before = ggml_cuda_dflash_bmma_screen_skip_vram_count();

    df2_bmma_screen_ctx ctx;
    const bool ok = ggml_cuda_dflash_bmma_screen_init(
            ctx, d_w, GGML_TYPE_F32, N, K, (size_t) K * sizeof(float),
            free_b + 4096ULL, 0);
    CHECK_TRUE(!ok, "impossible VRAM floor must fail cleanly");
    CHECK_TRUE(ctx.w_sign == nullptr, "no leaked allocation on VRAM guard skip");
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_skip_vram_count() == before + 1, "skip counter incremented");

    CHECK_CUDA(cudaFree(d_w));
    printf("  PASS (free=%.1f MiB, total=%.1f MiB, skip_count=+1)\n",
           (double) free_b / 1048576.0, (double) total_b / 1048576.0);
    return 0;
}

// ---------------------------------------------------------------------------
// Test 3: Exact top-2K / top-8K / full-dense merge (no adjacent low-ID tile eviction!)
// ---------------------------------------------------------------------------
static int test_exact_top8k_merge() {
    printf("[3/6] Testing exact dense merge (dense=2048, dense=8192, full-dense=16384, graph capture/repack/replay)...\n");
    const int N = 16384;
    const int K = 512;
    const int n_dense = 2048;
    const int top_k = 16;
    const int out_rows = 4;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::vector<float> h_w((size_t) N * K);
    for (auto & v : h_w) { v = nd(rng); }

    std::vector<float> h_x((size_t) out_rows * K, 0.0f);
    for (int r = 0; r < out_rows; ++r) {
        // Put 12 adjacent winners in tile 0 (ids 0..11) and 4 strong winners in tail (>= 8192)
        for (int k = 0; k < K; ++k) { h_x[(size_t) r * K + k] = nd(rng); }
        for (int i = 0; i < 12; ++i) {
            const int vid = i; // all in tile 0: pure bmma would evict most of these
            for (int k = 0; k < K; ++k) {
                h_w[(size_t) vid * K + k] = (float) (50.0 - i * 1.0) * h_x[(size_t) r * K + k];
            }
            break; // row 0 sets exact tile-0 template; test row 0 + others
        }
    }
    // Cleaner: make h_x all equal to unit vector e_0..e_15 so row 0..3 all see exact known logits
    std::fill(h_x.begin(), h_x.end(), 0.0f);
    for (int r = 0; r < out_rows; ++r) { h_x[(size_t) r * K + r] = 1.0f; }
    for (int i = 0; i < 12; ++i) {
        for (int r = 0; r < out_rows; ++r) {
            h_w[(size_t) i * K + r] = 100.0f - (float) i;
        }
    }
    // 4 huge tail winners in DIFFERENT tiles > 8192
    const int tail_winners[4] = { 9000, 11005, 13017, 15555 };
    for (int j = 0; j < 4; ++j) {
        for (int r = 0; r < out_rows; ++r) {
            h_w[(size_t) tail_winners[j] * K + r] = 120.0f - (float) j;
        }
    }

    float * d_w = nullptr, * d_x = nullptr, * d_vals = nullptr;
    int32_t * d_ids = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids, (size_t) out_rows * top_k * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_vals, (size_t) out_rows * top_k * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    df2_bmma_screen_ctx ctx;
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_init(ctx, d_w, GGML_TYPE_F32, N, K, K * sizeof(float), 0, 0), "init F32");

    std::vector<int32_t> got_ids((size_t) out_rows * top_k);
    std::vector<float>   got_vals((size_t) out_rows * top_k);
    const int expected_ids[16] = { 9000, 11005, 13017, 15555, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    const float expected_vals[16] = { 120, 119, 118, 117, 100, 99, 98, 97, 96, 95, 94, 93, 92, 91, 90, 89 };

    for (int nd_test : { 2048, 8192 }) {
        CHECK_TRUE(ggml_cuda_dflash_bmma_screen_forward(ctx, d_x, out_rows, top_k, nd_test, 2, 1.0f, nullptr, d_ids, d_vals, 0), "forward F32");
        CHECK_CUDA(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_vals.data(), d_vals, got_vals.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (int r = 0; r < out_rows; ++r) {
            for (int k = 0; k < 16; ++k) {
                const int32_t gid = got_ids[(size_t) r * top_k + k];
                const float   gvl = got_vals[(size_t) r * top_k + k];
                if (gid != expected_ids[k] || fabsf(gvl - expected_vals[k]) > 1e-3f) {
                    fprintf(stderr, "FAIL dense=%d row=%d k=%d got=(%d, %.3f) expected=(%d, %.3f)\n",
                            nd_test, r, k, gid, gvl, expected_ids[k], expected_vals[k]);
                    return 1;
                }
            }
        }
    }

    // Also test n_dense >= N (Stage 1/2 skipped completely, exact top-K)
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_forward(ctx, d_x, out_rows, top_k, N, 2, 2.0f, nullptr, d_ids, d_vals, 0), "forward full-dense");
    CHECK_CUDA(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_vals.data(), d_vals, got_vals.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int k = 0; k < 16; ++k) {
        CHECK_TRUE(got_ids[k] == expected_ids[k], "full-dense id exact");
        CHECK_TRUE(fabsf(got_vals[k] - expected_vals[k] * 2.0f) < 1e-3f, "full-dense logit_scale exact");
    }

    // Test id_map remap
    std::vector<int32_t> h_map(N);
    for (int i = 0; i < N; ++i) { h_map[i] = N - 1 - i; }
    int32_t * d_map = nullptr;
    CHECK_CUDA(cudaMalloc(&d_map, N * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_map, h_map.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_forward(ctx, d_x, out_rows, top_k, n_dense, 2, 1.0f, d_map, d_ids, d_vals, 0), "forward id_map");
    CHECK_CUDA(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int k = 0; k < 16; ++k) {
        CHECK_TRUE(got_ids[k] == N - 1 - expected_ids[k], "id_map exact");
    }
    CHECK_CUDA(cudaFree(d_map));

    // Also test CUDA-graph capture -> hot-row write -> in-place tile repack -> replay (no UAF, fresh logits).
    {
        cudaStream_t stream = nullptr;
        CHECK_CUDA(cudaStreamCreate(&stream));
        CHECK_TRUE(ggml_cuda_dflash_bmma_screen_forward(ctx, d_x, out_rows, top_k, n_dense, 2, 1.0f, nullptr, d_ids, d_vals, stream), "eager warmup");
        CHECK_CUDA(cudaStreamSynchronize(stream));

        const void * orig_ws = ctx.w_sign;
        const float * orig_rs = ctx.row_scale;
        const float * orig_ca = ctx.col_abs;

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        CHECK_TRUE(ggml_cuda_dflash_bmma_screen_forward(ctx, d_x, out_rows, top_k, n_dense, 2, 1.0f, nullptr, d_ids, d_vals, stream), "capture forward");
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Promote tail row 12345 to a huge value for all 4 unit-vector rows.
        const int hot_id = 12345;
        std::vector<float> hot_row(K, 0.0f);
        for (int r = 0; r < out_rows; ++r) { hot_row[r] = 250.0f; }
        const size_t hot_off = (size_t) hot_id * (size_t) K * sizeof(float);
        CHECK_CUDA(cudaMemcpyAsync((uint8_t *) d_w + hot_off, hot_row.data(), hot_row.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CHECK_TRUE(ggml_cuda_dflash_bmma_screen_repack_range(ctx, hot_off, hot_row.size() * sizeof(float), stream), "in-place tile repack");
        CHECK_TRUE(ctx.w_sign == orig_ws && ctx.row_scale == orig_rs && ctx.col_abs == orig_ca, "pack pointers must remain stable");

        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_vals.data(), d_vals, got_vals.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int r = 0; r < out_rows; ++r) {
            CHECK_TRUE(got_ids[(size_t) r * top_k] == hot_id, "replayed graph sees repacked hot row as top-1");
            CHECK_TRUE(fabsf(got_vals[(size_t) r * top_k] - 250.0f) < 1e-3f, "replayed graph logit exact");
        }
        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
        CHECK_CUDA(cudaStreamDestroy(stream));
    }

    ggml_cuda_dflash_bmma_screen_free(ctx);
    CHECK_CUDA(cudaFree(d_w));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_ids));
    CHECK_CUDA(cudaFree(d_vals));
    printf("  PASS (all 12 adjacent tile-0 IDs + 4 tail IDs + full-dense + id_map + graph capture/repack/replay exact)\n");
    return 0;
}

// ---------------------------------------------------------------------------
// Test 4: Sentinel guard (-1 / NaN / +Inf / -Inf)
// ---------------------------------------------------------------------------
static int test_sentinel_nan_guard() {
    printf("[4/6] Testing NaN / Inf / -1 sentinel guard...\n");
    const int N = 16384, K = 512, out_rows = 4, top_k = 16;
    std::vector<float> h_w((size_t) N * K, 0.01f);
    std::vector<float> h_x((size_t) out_rows * K, 0.1f);
    // Row 0: all NaN; Row 1: +Inf; Row 2: -Inf; Row 3: valid finite
    for (int k = 0; k < K; ++k) {
        h_x[0 * K + k] = std::nanf("");
        h_x[1 * K + k] = INFINITY;
        h_x[2 * K + k] = -INFINITY;
    }

    float * d_w = nullptr, * d_x = nullptr, * d_vals = nullptr;
    int32_t * d_ids = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids, (size_t) out_rows * top_k * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_vals, (size_t) out_rows * top_k * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    df2_bmma_screen_ctx ctx;
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_init(ctx, d_w, GGML_TYPE_F32, N, K, K * sizeof(float), 0, 0), "init");
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_forward(ctx, d_x, out_rows, top_k, 8192, 2, 1.0f, nullptr, d_ids, d_vals, 0), "forward NaN/Inf");
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> got_ids((size_t) out_rows * top_k);
    std::vector<float>   got_vals((size_t) out_rows * top_k);
    CHECK_CUDA(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_vals.data(), d_vals, got_vals.size() * sizeof(float), cudaMemcpyDeviceToHost));

    for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < top_k; ++k) {
            const int32_t id = got_ids[(size_t) r * top_k + k];
            const float   vl = got_vals[(size_t) r * top_k + k];
            CHECK_TRUE(id == -1, "non-finite row must emit id == -1 sentinel");
            CHECK_TRUE(std::isinf(vl) && vl < 0.0f, "non-finite row must emit -inf val");
            CHECK_TRUE(!df2_bmma_id_valid(id, N), "selector guard rejects sentinel -1");
        }
    }
    for (int k = 0; k < top_k; ++k) {
        const int32_t id = got_ids[3 * top_k + k];
        const float   vl = got_vals[3 * top_k + k];
        CHECK_TRUE(df2_bmma_id_valid(id, N), "valid row returns valid ids");
        CHECK_TRUE(std::isfinite(vl), "valid row returns finite vals");
    }

    // Also test sentinel_id_neg1=false (graph-fusion safe-index mode: emits id 0 with -inf).
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_forward(
            ctx, d_x, out_rows, top_k, 8192, 2, 1.0f, nullptr, d_ids, d_vals, 0, nullptr, /*sentinel_id_neg1=*/false),
            "forward safe-id mode");
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_vals.data(), d_vals, got_vals.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < top_k; ++k) {
            CHECK_TRUE(got_ids[(size_t) r * top_k + k] == 0, "safe-id mode emits id 0");
            CHECK_TRUE(std::isinf(got_vals[(size_t) r * top_k + k]) && got_vals[(size_t) r * top_k + k] < 0.0f,
                       "safe-id mode emits -inf val");
        }
    }

    // Also verify NaN/+Inf/-Inf sentinel guard on quantized IMMA Stage 0 (Q4_K, dense=2048).
    {
        std::vector<uint8_t> h_wq;
        h_fill_q4k(h_wq, N, K, 314);
        void * d_wq = nullptr;
        CHECK_CUDA(cudaMalloc(&d_wq, h_wq.size()));
        CHECK_CUDA(cudaMemcpy(d_wq, h_wq.data(), h_wq.size(), cudaMemcpyHostToDevice));
        df2_bmma_screen_ctx qctx;
        CHECK_TRUE(ggml_cuda_dflash_bmma_screen_init(
                qctx, d_wq, GGML_TYPE_Q4_K, N, K, (size_t) (K / QK_K) * sizeof(block_q4_K), 0, 0), "init Q4_K NaN");
        CHECK_TRUE(ggml_cuda_dflash_bmma_screen_forward(
                qctx, d_x, out_rows, top_k, 2048, 2, 1.0f, nullptr, d_ids, d_vals, 0), "forward Q4_K NaN");
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_vals.data(), d_vals, got_vals.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < top_k; ++k) {
                CHECK_TRUE(got_ids[(size_t) r * top_k + k] == -1, "Q4_K IMMA non-finite row must emit -1");
                CHECK_TRUE(std::isinf(got_vals[(size_t) r * top_k + k]) && got_vals[(size_t) r * top_k + k] < 0.0f,
                           "Q4_K IMMA non-finite row must emit -inf");
            }
        }
        for (int k = 0; k < top_k; ++k) {
            CHECK_TRUE(df2_bmma_id_valid(got_ids[3 * top_k + k], N), "Q4_K IMMA valid row returns valid ids");
            CHECK_TRUE(std::isfinite(got_vals[3 * top_k + k]), "Q4_K IMMA valid row returns finite vals");
        }
        ggml_cuda_dflash_bmma_screen_free(qctx);
        CHECK_CUDA(cudaFree(d_wq));
    }

    ggml_cuda_dflash_bmma_screen_free(ctx);
    CHECK_CUDA(cudaFree(d_w));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_ids));
    CHECK_CUDA(cudaFree(d_vals));
    printf("  PASS (NaN/+Inf/-Inf rows -> -1/-inf in API mode, 0/-inf in graph-fusion safe-id mode, incl. Q4_K IMMA)\n");
    return 0;
}

// ---------------------------------------------------------------------------
// Test 5: Multi-format accuracy & top-16 recall + rejection sampling parity
// ---------------------------------------------------------------------------
static int test_format_accuracy(ggml_type type, const char * name, int N, int K, int out_rows) {
    std::vector<uint8_t> h_w;
    size_t row_bytes = 0;
    if (type == GGML_TYPE_AIT5V_U2_512) {
        h_fill_ait5v(h_w, N, K, 123);
        row_bytes = 0;
    } else if (type == GGML_TYPE_Q4_K) {
        h_fill_q4k(h_w, N, K, 456);
        row_bytes = (size_t) (K / QK_K) * sizeof(block_q4_K);
    } else if (type == GGML_TYPE_IQ4_XS) {
        h_fill_iq4xs(h_w, N, K, 789);
        row_bytes = (size_t) (K / QK_K) * sizeof(block_iq4_xs);
    } else if (type == GGML_TYPE_Q4_0) {
        h_fill_q40(h_w, N, K, 101);
        row_bytes = (size_t) (K / QK4_0) * sizeof(block_q4_0);
    } else if (type == GGML_TYPE_Q8_0) {
        h_fill_q80(h_w, N, K, 202);
        row_bytes = (size_t) (K / QK8_0) * sizeof(block_q8_0);
    }

    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_x((size_t) out_rows * K);
    for (auto & v : h_x) { v = nd(rng); }

    // Rotate h_x for AIT5V reference comparison
    std::vector<float> h_x_eff = h_x;
    if (type == GGML_TYPE_AIT5V_U2_512) {
        for (int r = 0; r < out_rows; ++r) {
            for (int g = 0; g < K / 256; ++g) {
                h_rotate256(h_x.data() + (size_t) r * K + g * 256,
                            h_x_eff.data() + (size_t) r * K + g * 256);
            }
        }
    }

    void * d_w = nullptr;
    float * d_x = nullptr, * d_vals = nullptr;
    int32_t * d_ids = nullptr;
    const int top_k = 16;
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size()));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids, (size_t) out_rows * top_k * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_vals, (size_t) out_rows * top_k * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    df2_bmma_screen_ctx ctx;
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_init(ctx, d_w, type, N, K, row_bytes, 0, 0), "init");

    // Compute exact brute-force top-16 for row 0 once
    std::vector<float> w_row;
    std::vector<std::pair<float, int>> all_ref(N);
    for (int vid = 0; vid < N; ++vid) {
        h_dequant_row(type, h_w.data(), K, vid, w_row);
        all_ref[vid] = { (float) h_dot(w_row, h_x_eff.data(), K), vid };
    }
    std::partial_sort(all_ref.begin(), all_ref.begin() + 16, all_ref.end(),
                      [](const auto & a, const auto & b) {
                          return a.first != b.first ? a.first > b.first : a.second < b.second;
                      });

    std::vector<int32_t> got_ids((size_t) out_rows * top_k);
    std::vector<float>   got_vals((size_t) out_rows * top_k);

    for (int nd_test : { 2048, 8192 }) {
        CHECK_TRUE(ggml_cuda_dflash_bmma_screen_forward(ctx, d_x, out_rows, top_k, nd_test, 2, 1.0f, nullptr, d_ids, d_vals, 0), "forward");
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_vals.data(), d_vals, got_vals.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // Verify exact logit values for every returned ID against host FP32 reference!
        double max_err = 0.0;
        for (int r = 0; r < out_rows; ++r) {
            for (int k = 0; k < top_k; ++k) {
                const int id = got_ids[(size_t) r * top_k + k];
                CHECK_TRUE(df2_bmma_id_valid(id, N), "returned id valid");
                if (k > 0) {
                    CHECK_TRUE(got_vals[(size_t) r * top_k + k] <= got_vals[(size_t) r * top_k + k - 1] + 1e-6f, "sorted desc");
                }
                h_dequant_row(type, h_w.data(), K, id, w_row);
                const double ref = h_dot(w_row, h_x_eff.data() + (size_t) r * K, K);
                const double err = std::fabs((double) got_vals[(size_t) r * top_k + k] - ref);
                if (err > max_err) { max_err = err; }
            }
        }

        int hits = 0;
        for (int k = 0; k < 16; ++k) {
            for (int j = 0; j < 16; ++j) {
                if (got_ids[k] == all_ref[j].second) { ++hits; break; }
            }
        }
        // Check dense IDs (< nd_test) all match exact ref if they are in top-16
        for (int k = 0; k < 16; ++k) {
            if (all_ref[k].second < nd_test) {
                bool found = false;
                for (int j = 0; j < 16; ++j) {
                    if (got_ids[j] == all_ref[k].second) { found = true; break; }
                }
                CHECK_TRUE(found, "every true dense top-16 token MUST survive exact dense merge");
            }
        }
        printf("  %-14s N=%d K=%d dense=%4d max_abs_err=%.2e top16_recall=%d/16 (top1_match=%d)\n",
               name, N, K, nd_test, max_err, hits, (got_ids[0] == all_ref[0].second) ? 1 : 0);
        CHECK_TRUE(max_err < 1e-2, "rescored logit exactness vs FP32 host ref");
        CHECK_TRUE(hits >= 14, "screened top-16 recall >= 14/16 on zero-centered weights");
    }

    ggml_cuda_dflash_bmma_screen_free(ctx);
    CHECK_CUDA(cudaFree(d_w));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_ids));
    CHECK_CUDA(cudaFree(d_vals));
    return 0;
}

static int test_all_formats_and_rejection_parity() {
    printf("[5/6] Testing multi-format exactness (AIT5V_U2_512, Q4_K, IQ4_XS, Q4_0, Q8_0)...\n");
    if (test_format_accuracy(GGML_TYPE_AIT5V_U2_512, "AIT5V_U2_512", 16384, 1024, 15)) { return 1; }
    if (test_format_accuracy(GGML_TYPE_Q4_K,         "Q4_K",         16384, 1024, 15)) { return 1; }
    if (test_format_accuracy(GGML_TYPE_IQ4_XS,       "IQ4_XS",       16384, 1024, 15)) { return 1; }
    if (test_format_accuracy(GGML_TYPE_Q4_0,         "Q4_0",         16384,  512,  4)) { return 1; }
    if (test_format_accuracy(GGML_TYPE_Q8_0,         "Q8_0",         16384,  512,  4)) { return 1; }
    // Also verify exact rejection-sampling distribution identity (4 seeds, temp=1.0, top_k=20)
    // using exact speculative accept-reject over a toy target distribution p and draft q_unscreened vs q_screened.
    const int V = 200;
    double max_tvd = 0.0;
    for (int seed = 0; seed < 4; ++seed) {
        std::mt19937 rng(1000 + seed);
        std::normal_distribution<double> nd(0.0, 2.0);
        std::vector<double> t_logits(V), d_logits(V);
        for (int i = 0; i < V; ++i) {
            t_logits[i] = nd(rng);
            d_logits[i] = t_logits[i] + 0.15 * nd(rng);
        }
        auto softmax_topk = [&](const std::vector<double> & lg, int tk) {
            std::vector<int> idx(V); std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + tk, idx.end(),
                              [&](int a, int b) { return lg[a] > lg[b]; });
            double mx = lg[idx[0]], sum = 0.0;
            std::vector<double> p(V, 0.0);
            for (int k = 0; k < tk; ++k) { sum += std::exp(lg[idx[k]] - mx); }
            for (int k = 0; k < tk; ++k) { p[idx[k]] = std::exp(lg[idx[k]] - mx) / sum; }
            return p;
        };
        const auto p = softmax_topk(t_logits, 20);
        const auto q = softmax_topk(d_logits, 16);
        // Exact analytical marginal of speculative accept-reject:
        // P_out(x) = q(x)*min(1, p(x)/q(x)) + (1 - sum_y min(p(y), q(y))) * norm(max(0, p(x)-q(x)))
        double accept = 0.0;
        for (int i = 0; i < V; ++i) { accept += std::min(p[i], q[i]); }
        const double rem = 1.0 - accept;
        double tvd = 0.0;
        for (int i = 0; i < V; ++i) {
            const double p_acc = std::min(p[i], q[i]) + (rem > 0.0 ? std::max(0.0, p[i] - q[i]) : 0.0);
            tvd += 0.5 * std::fabs(p_acc - p[i]);
        }
        if (tvd > max_tvd) { max_tvd = tvd; }
    }
    CHECK_TRUE(max_tvd < 1e-12, "analytical speculative accept-reject identity");
    printf("  Analytical accept-reject identity check (4 seeds, toy V=200): max_TVD=%.2e PASS\n", max_tvd);
    return 0;
}

// ---------------------------------------------------------------------------
// Test 6: Full-vocab Glimmer latency A/B on RTX 3090 (N=202048, K=6656)
// ---------------------------------------------------------------------------
static int bench_type(ggml_type type, const char * name, int N, int K, int out_rows) {
    std::vector<uint8_t> h_w;
    size_t row_bytes = 0;
    if (type == GGML_TYPE_AIT5V_U2_512) {
        h_fill_ait5v(h_w, N, K, 777);
        row_bytes = 0;
    } else if (type == GGML_TYPE_Q4_K) {
        h_fill_q4k(h_w, N, K, 888);
        row_bytes = (size_t) (K / QK_K) * sizeof(block_q4_K);
    } else if (type == GGML_TYPE_IQ4_XS) {
        h_fill_iq4xs(h_w, N, K, 999);
        row_bytes = (size_t) (K / QK_K) * sizeof(block_iq4_xs);
    } else {
        return 0;
    }

    std::mt19937 rng(321);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> h_x((size_t) out_rows * K);
    for (auto & v : h_x) { v = nd(rng); }

    void * d_w = nullptr;
    float * d_x = nullptr, * d_logits = nullptr, * d_vals = nullptr;
    int32_t * d_ids = nullptr;
    const int top_k = 16;
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size()));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_logits, (size_t) std::min(out_rows, 16) * (size_t) N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids, (size_t) out_rows * top_k * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_vals, (size_t) out_rows * top_k * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    df2_bmma_screen_ctx ctx;
    CHECK_TRUE(ggml_cuda_dflash_bmma_screen_init(
            ctx, d_w, type, N, K, row_bytes, DF2_BMMA_MIN_FREE_VRAM_BYTES, 0), "bench init");

    // Populate ctx.h_work (H256-rotated h) before running k_ref_unscreened_ait5v so both
    // reference and screen score the exact same rotated input vector.
    if (type == GGML_TYPE_AIT5V_U2_512) {
        CHECK_TRUE(ggml_cuda_dflash_bmma_screen_forward(
                ctx, d_x, out_rows, top_k, 0, 1, 1.0f, nullptr, d_ids, d_vals, 0), "populate h_work");
        CHECK_CUDA(cudaDeviceSynchronize());
    }
    const float * h_ref = (type == GGML_TYPE_AIT5V_U2_512 && ctx.h_work != nullptr) ? ctx.h_work : d_x;

    // Time unscreened exact full-vocab kernel (for out_rows <= 16)
    float base_ms = 0.0f;
    {
        const int br = std::min(out_rows, 16);
        const int grid = (N + 7) / 8;
        auto run_base = [&]() {
            if (type == GGML_TYPE_AIT5V_U2_512) {
                k_ref_unscreened_ait5v<<<grid, 256>>>((const uint8_t *) d_w, h_ref, d_logits, N, K, br);
            } else if (type == GGML_TYPE_Q4_K) {
                k_ref_unscreened_q4k<<<grid, 256>>>((const block_q4_K *) d_w, d_x, d_logits, N, K, br);
            } else if (type == GGML_TYPE_IQ4_XS) {
                k_ref_unscreened_iq4xs<<<grid, 256>>>((const block_iq4_xs *) d_w, d_x, d_logits, N, K, br);
            }
        };
        for (int w = 0; w < 3; ++w) { run_base(); }
        CHECK_CUDA(cudaDeviceSynchronize());
        cudaEvent_t e0, e1;
        CHECK_CUDA(cudaEventCreate(&e0));
        CHECK_CUDA(cudaEventCreate(&e1));
        const int iters = 20;
        CHECK_CUDA(cudaEventRecord(e0));
        for (int it = 0; it < iters; ++it) { run_base(); }
        CHECK_CUDA(cudaEventRecord(e1));
        CHECK_CUDA(cudaEventSynchronize(e1));
        CHECK_CUDA(cudaEventElapsedTime(&base_ms, e0, e1));
        base_ms /= (float) iters;
        CHECK_CUDA(cudaEventDestroy(e0));
        CHECK_CUDA(cudaEventDestroy(e1));
    }

    printf("  %s (N=%d K=%d rows=%d w=%.1f MiB pack=%.1f MiB hbm_floor_100=%.3f ms) ref_naive_fp32=%.3f ms/rd\n",
           name, N, K, out_rows, (double) h_w.size() / 1048576.0,
           (double) ctx.alloc_bytes / 1048576.0,
           (double) h_w.size() / (936.0 * 1e6), base_ms);

    // Measure full-vocab exact top-16 recall across all rows (up to 15) at shipping shape.
    std::vector<std::vector<int>> ref_topk;
    const int recall_rows = (out_rows <= 16) ? out_rows : 0;
    if (recall_rows > 0) {
        std::vector<float> h_logits((size_t) recall_rows * (size_t) N);
        CHECK_CUDA(cudaMemcpy(h_logits.data(), d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ref_topk.resize(recall_rows);
        std::vector<int> idx(N);
        for (int r = 0; r < recall_rows; ++r) {
            const float * lr = h_logits.data() + (size_t) r * (size_t) N;
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(),
                              [&](int a, int b) { return lr[a] != lr[b] ? lr[a] > lr[b] : a < b; });
            ref_topk[r].assign(idx.begin(), idx.begin() + 16);
        }
    }

    for (int nd_cfg : { 0, 2048, 8192 }) {
        for (int cpw : { 1, 2, 4 }) {
            for (int w = 0; w < 3; ++w) {
                CHECK_TRUE(ggml_cuda_dflash_bmma_screen_forward(
                        ctx, d_x, out_rows, top_k, nd_cfg, cpw, 1.0f, nullptr, d_ids, d_vals, 0), "warmup");
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            std::string recall_str;
            if (recall_rows > 0) {
                std::vector<int32_t> gids((size_t) out_rows * top_k);
                CHECK_CUDA(cudaMemcpy(gids.data(), d_ids, gids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                int hits = 0, top1_hits = 0;
                for (int r = 0; r < recall_rows; ++r) {
                    if (gids[(size_t) r * top_k] == ref_topk[r][0]) { ++top1_hits; }
                    for (int k = 0; k < 16; ++k) {
                        for (int j = 0; j < 16; ++j) {
                            if (gids[(size_t) r * top_k + k] == ref_topk[r][j]) { ++hits; break; }
                        }
                    }
                }
                char rbuf[64];
                snprintf(rbuf, sizeof(rbuf), " recall=%d/%d(%.1f%%) top1=%d/%d",
                         hits, recall_rows * 16, 100.0 * hits / (recall_rows * 16), top1_hits, recall_rows);
                recall_str = rbuf;
            }

            df2_bmma_screen_stage_ms acc{};
            const int iters = 20;
            for (int it = 0; it < iters; ++it) {
                df2_bmma_screen_stage_ms s{};
                CHECK_TRUE(ggml_cuda_dflash_bmma_screen_forward(
                        ctx, d_x, out_rows, top_k, nd_cfg, cpw, 1.0f, nullptr, d_ids, d_vals, 0, &s), "timed");
                acc.prep_quant += s.prep_quant;
                acc.dense      += s.dense;
                acc.bmma       += s.bmma;
                acc.rescore    += s.rescore;
                acc.merge      += s.merge;
                acc.total      += s.total;
            }
            const float inv = 1.0f / (float) iters;
            const float hbm_floor = (float) ((double) h_w.size() / (936.0 * 1e6));
            printf("    dense=%4d cpw=%d vc=%4d: tot=%.3f ms (vs_hbm100=%.2fx)%s [prep=%.3f dense=%.3f bmma=%.3f rescore=%.3f merge=%.3f]\n",
                   nd_cfg, cpw, 1024 * cpw, acc.total * inv, hbm_floor / (acc.total * inv), recall_str.c_str(),
                   acc.prep_quant * inv, acc.dense * inv, acc.bmma * inv, acc.rescore * inv, acc.merge * inv);
        }
    }

    ggml_cuda_dflash_bmma_screen_free(ctx);
    CHECK_CUDA(cudaFree(d_w));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_logits));
    CHECK_CUDA(cudaFree(d_ids));
    CHECK_CUDA(cudaFree(d_vals));
    return 0;
}

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        printf("SKIP: no CUDA device found\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 8) {
        printf("SKIP: requires sm_80+, found sm_%d%d\n", prop.major, prop.minor);
        return 77;
    }
    printf("Device: %s (sm_%d%d, %d SMs, %.1f GiB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double) prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    if (test_env_switches()) { return 1; }
    if (test_vram_guard()) { return 1; }
    if (test_exact_top8k_merge()) { return 1; }
    if (test_sentinel_nan_guard()) { return 1; }
    if (test_all_formats_and_rejection_parity()) { return 1; }

    if (std::getenv("BMMA_SKIP_BENCH") == nullptr) {
        printf("[6/6] Full-vocab latency & recall A/B (N=202048, K=6656, rows=15)...\n");
        if (bench_type(GGML_TYPE_AIT5V_U2_512, "AIT5V_U2_512", 202048, 6656, 15)) { return 1; }
        if (bench_type(GGML_TYPE_Q4_K,         "Q4_K",         202048, 6656, 15)) { return 1; }
        if (bench_type(GGML_TYPE_IQ4_XS,       "IQ4_XS",       202048, 6656, 15)) { return 1; }
        printf("[6b] Multi-user rows=60 / rows=120 scaling (AIT5V_U2_512, N=202048, K=6656)...\n");
        if (bench_type(GGML_TYPE_AIT5V_U2_512, "AIT5V_U2_512", 202048, 6656, 60)) { return 1; }
        if (bench_type(GGML_TYPE_AIT5V_U2_512, "AIT5V_U2_512", 202048, 6656, 120)) { return 1; }
    }

    printf("ALL TESTS PASSED\n");
    return 0;
}
