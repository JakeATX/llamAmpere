// CPU-only bit-exact & real-GGUF accuracy verification for Option 2:
//   Planar 16B-Aligned NVFP4 Repack + Zero-LUT Subnormal-Scale FP16x2 Unpack (HFMA2 M=1..4 & HMMA.16816 M=4..32)
// Compile & run strictly on CPU (no CUDA runtime, no GPU device touched):
//   g++ -O3 -std=c++17 tests/test-nvfp4-planar-cpu.cpp -o /tmp/test_nvfp4_planar_cpu && /tmp/test_nvfp4_planar_cpu

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

// =====================================================================================================================
// Exact IEEE-754 FP16 (binary16) software conversion (round-to-nearest-even, full subnormal support, matches SM 8.6)
// =====================================================================================================================
static float fp16_to_fp32(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            // Subnormal: (-1)^s * m * 2^-24
            float v = std::ldexp((float) m, -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static uint16_t fp32_to_fp16_rn(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t s = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7FFFFFFFu;
    if (absx >= 0x47800000u) { // >= 65536 -> Inf or NaN
        if (absx > 0x7F800000u) {
            return (uint16_t) (s | 0x7E00u | ((absx >> 13) & 0x1FFu));
        }
        return (uint16_t) (s | 0x7C00u);
    }
    if (absx < 0x38800000u) { // < 2^-14 -> subnormal or zero
        if (absx < 0x33000000u) { // < 2^-25
            return (uint16_t) s;
        }
        const uint32_t e = (absx >> 23);
        const uint32_t shift = 126u - e; // 14..24
        const uint32_t mant = (absx & 0x7FFFFFu) | 0x800000u;
        const uint32_t half_lsb = 1u << (shift - 1);
        const uint32_t rem = mant & ((1u << shift) - 1);
        uint32_t q = mant >> shift;
        if (rem > half_lsb || (rem == half_lsb && (q & 1u))) {
            q++;
        }
        return (uint16_t) (s | q);
    }
    const uint32_t e = ((absx >> 23) - 112u);
    const uint32_t mant = absx & 0x7FFFFFu;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t q = (e << 10) | (mant >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q++;
    }
    return (uint16_t) (s | q);
}

static uint16_t fp16_fma(uint16_t a, uint16_t b, uint16_t c) {
    return fp32_to_fp16_rn(std::fmaf(fp16_to_fp32(a), fp16_to_fp32(b), fp16_to_fp32(c)));
}

// =====================================================================================================================
// Exact mirror of nvfp4-planar.cuh bit-pack / Zero-LUT unpack / UE4M3*2^14
// =====================================================================================================================
static uint16_t nvfp4p_pack_half16(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    const uint32_t sa = (a >> 3) & 1u, ma = a & 7u;
    const uint32_t sb = (b >> 3) & 1u, mb = b & 7u;
    const uint32_t sc = (c >> 3) & 1u, mc = c & 7u;
    const uint32_t sd = (d >> 3) & 1u, md = d & 7u;
    return (uint16_t) (
        (sa << 15) | (sc << 14) | (sd << 13) | (sb << 12) |
        (ma <<  9) | (mb <<  6) | (mc <<  3) | (md <<  0)
    );
}

static void nvfp4p_unpack_half16(uint16_t h, uint32_t & a, uint32_t & b, uint32_t & c, uint32_t & d) {
    a = (((uint32_t) (h >> 15) & 1u) << 3) | (((uint32_t) h >> 9) & 7u);
    b = (((uint32_t) (h >> 12) & 1u) << 3) | (((uint32_t) h >> 6) & 7u);
    c = (((uint32_t) (h >> 14) & 1u) << 3) | (((uint32_t) h >> 3) & 7u);
    d = (((uint32_t) (h >> 13) & 1u) << 3) | (((uint32_t) h >> 0) & 7u);
}

static void nvfp4p_unpack_sb0(uint32_t w, uint32_t & h0, uint32_t & h1) {
    h0 = w & 0x8E008E00u;
    h1 = (w << 3) & 0x8E008E00u;
}

static void nvfp4p_unpack_sb1(uint32_t w, uint32_t & h2, uint32_t & h3) {
    h2 = ((w << 1) & 0x80008000u) | ((w << 6) & 0x0E000E00u);
    h3 = ((w << 2) & 0x80008000u) | ((w << 9) & 0x0E000E00u);
}

static float nvfp4p_ue4m3_to_fp32_p14(uint32_t s) {
    s &= 0x7Fu;
    const uint32_t bits = 0x43000000u + (s << 20);
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    const float sub = std::fmaf(v, 2.0f, -256.0f);
    const float res = (s < 8u) ? sub : v;
    return (s == 0x7Fu) ? 0.0f : res;
}

static float ref_ue4m3_true(uint8_t x) {
    x &= 0x7Fu;
    if (x == 0 || x == 0x7Fu) {
        return 0.0f;
    }
    const int e = (x >> 3) & 0xF;
    const int m = x & 0x7;
    if (e == 0) {
        return std::ldexp((float) m, -9);
    }
    return std::ldexp(1.0f + (float) m / 8.0f, e - 7);
}

static constexpr float k_e2m1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};
static constexpr int8_t k_mxfp4_2x[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0,-1,-2,-3,-4,-6,-8,-12
};

// Repack CPU reference: exact match to k_nvfp4_repack_planar
static void repack_planar_cpu(const uint8_t * src, uint8_t * dst, int64_t K, int64_t R, int64_t E) {
    const int64_t nb_hb = K / 32;
    const int64_t row_bytes_src = (K / 64) * 36;
    const int64_t exp_bytes = R * row_bytes_src;
    for (int64_t e = 0; e < E; ++e) {
        uint8_t * exp_dst = dst + e * exp_bytes;
        for (int64_t r = 0; r < R; ++r) {
            const uint8_t * row_src = src + e * exp_bytes + r * row_bytes_src;
            uint32_t * dst_codes  = (uint32_t *) (exp_dst + r * (K / 2));
            uint16_t * dst_scales = (uint16_t *) (exp_dst + R * (K / 2) + r * (K / 16));
            for (int64_t hb = 0; hb < nb_hb; ++hb) {
                const uint8_t * blk = row_src + (hb >> 1) * 36;
                const int hsel = (int) (hb & 1);
                const uint8_t * qs16 = blk + 4 + 16 * hsel;
                for (int t = 0; t < 4; ++t) {
                    const uint8_t s0_e0 = qs16[0 + 2*t];
                    const uint8_t s0_e1 = qs16[0 + 2*t + 1];
                    const uint8_t s1_e0 = qs16[8 + 2*t];
                    const uint8_t s1_e1 = qs16[8 + 2*t + 1];
                    const uint16_t lo16 = nvfp4p_pack_half16(s0_e0 & 0xFu, s0_e0 >> 4, s1_e0 & 0xFu, s1_e0 >> 4);
                    const uint16_t hi16 = nvfp4p_pack_half16(s0_e1 & 0xFu, s0_e1 >> 4, s1_e1 & 0xFu, s1_e1 >> 4);
                    dst_codes[hb * 4 + t] = (uint32_t) lo16 | ((uint32_t) hi16 << 16);
                }
                dst_scales[hb] = (uint16_t) blk[2 * hsel] | ((uint16_t) blk[2 * hsel + 1] << 8);
            }
        }
    }
}

static void unpack_planar_cpu(const uint8_t * src, uint8_t * dst, int64_t K, int64_t R, int64_t E) {
    const int64_t nb_hb = K / 32;
    const int64_t row_bytes_dst = (K / 64) * 36;
    const int64_t exp_bytes = R * row_bytes_dst;
    for (int64_t e = 0; e < E; ++e) {
        const uint8_t * exp_src = src + e * exp_bytes;
        for (int64_t r = 0; r < R; ++r) {
            const uint32_t * src_codes  = (const uint32_t *) (exp_src + r * (K / 2));
            const uint16_t * src_scales = (const uint16_t *) (exp_src + R * (K / 2) + r * (K / 16));
            uint8_t * row_dst = dst + e * exp_bytes + r * row_bytes_dst;
            for (int64_t hb = 0; hb < nb_hb; ++hb) {
                uint8_t * blk = row_dst + (hb >> 1) * 36;
                const int hsel = (int) (hb & 1);
                uint8_t * qs16 = blk + 4 + 16 * hsel;
                for (int t = 0; t < 4; ++t) {
                    const uint32_t w = src_codes[hb * 4 + t];
                    uint32_t a0, b0, c0, d0, a1, b1, c1, d1;
                    nvfp4p_unpack_half16((uint16_t) (w & 0xFFFFu), a0, b0, c0, d0);
                    nvfp4p_unpack_half16((uint16_t) (w >> 16),     a1, b1, c1, d1);
                    qs16[0 + 2*t]     = (uint8_t) (a0 | (b0 << 4));
                    qs16[0 + 2*t + 1] = (uint8_t) (a1 | (b1 << 4));
                    qs16[8 + 2*t]     = (uint8_t) (c0 | (d0 << 4));
                    qs16[8 + 2*t + 1] = (uint8_t) (c1 | (d1 << 4));
                }
                const uint16_t sc16 = src_scales[hb];
                blk[2 * hsel]     = (uint8_t) (sc16 & 0xFFu);
                blk[2 * hsel + 1] = (uint8_t) (sc16 >> 8);
            }
        }
    }
}

// =====================================================================================================================
// Reference FP64, Baseline Q8_1 DP4A, Planar HFMA2, and Planar HMMA.16816.F32.F16 simulators
// =====================================================================================================================
static double ref_deq_nvfp4(const uint8_t * row, int i) {
    const uint8_t * blk = row + 36 * (i / 64);
    const int w = i % 64, sb = w / 16, o = w % 16;
    const uint8_t sc = blk[sb];
    const uint8_t b = blk[4 + 8 * sb + (o & 7)];
    const int nib = (o < 8) ? (b & 15) : (b >> 4);
    return (double) k_e2m1[nib] * (double) ref_ue4m3_true(sc);
}

static void matmul_ref_f64(const uint8_t * w_nvfp4, const float * x, float * y, int R, int K, int M, float ws) {
    const int64_t row_bytes = (K / 64) * 36;
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < R; ++r) {
            const uint8_t * row = w_nvfp4 + r * row_bytes;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += ref_deq_nvfp4(row, k) * (double) x[(int64_t) m * K + k];
            }
            y[(int64_t) m * R + r] = (float) (acc * (double) ws);
        }
    }
}

static void matmul_q8_1_dp4a(const uint8_t * w_nvfp4, const float * x, float * y, int R, int K, int M, float ws) {
    const int64_t row_bytes = (K / 64) * 36;
    const int nb = K / 32;
    std::vector<int8_t> xq((size_t) M * K);
    std::vector<float>  xd((size_t) M * nb);
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[(int64_t) m * K + b * 32 + j]));
            const float d = amax / 127.0f;
            xd[(int64_t) m * nb + b] = fp16_to_fp32(fp32_to_fp16_rn(d)); // block_q8_1 stores d in fp16!
            for (int j = 0; j < 32; ++j) {
                xq[(int64_t) m * K + b * 32 + j] = (amax == 0.0f) ? 0 : (int8_t) std::round(x[(int64_t) m * K + b * 32 + j] / d);
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < R; ++r) {
            const uint8_t * row = w_nvfp4 + r * row_bytes;
            float sum = 0.0f;
            for (int b = 0; b < K / 64; ++b) {
                const uint8_t * blk = row + 36 * b;
                for (int sb = 0; sb < 4; ++sb) {
                    int sumi = 0;
                    const int k0 = b * 64 + sb * 16;
                    for (int o = 0; o < 8; ++o) {
                        const uint8_t byte = blk[4 + 8 * sb + o];
                        sumi += (int) k_mxfp4_2x[byte & 15] * (int) xq[(int64_t) m * K + k0 + o];
                        sumi += (int) k_mxfp4_2x[byte >> 4] * (int) xq[(int64_t) m * K + k0 + o + 8];
                    }
                    const float d = (ref_ue4m3_true(blk[sb]) * 0.5f) * xd[(int64_t) m * nb + b * 2 + (sb >> 1)];
                    sum += d * (float) sumi;
                }
            }
            y[(int64_t) m * R + r] = sum * ws;
        }
    }
}

static void convert_x_scaled_f16(const float * x, std::vector<uint16_t> & xh, std::vector<float> & inv_sx, int K, int M) {
    xh.resize((size_t) M * K);
    inv_sx.resize(M);
    for (int m = 0; m < M; ++m) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::fmax(amax, std::fabs(x[(int64_t) m * K + k]));
        inv_sx[m] = amax * (1.0f / 32768.0f);
        const float sx = (amax > 0.0f) ? (32768.0f / amax) : 0.0f;
        for (int k = 0; k < K; ++k) {
            xh[(int64_t) m * K + k] = fp32_to_fp16_rn(x[(int64_t) m * K + k] * sx);
        }
    }
}

// Exact bit-level simulation of k_nvfp4p_dense_hfma2 (Planar Zero-LUT HFMA2)
static void matmul_planar_hfma2(const uint8_t * wp, const float * x, float * y, int R, int K, int M, float ws) {
    std::vector<uint16_t> xh;
    std::vector<float> inv_sx;
    convert_x_scaled_f16(x, xh, inv_sx, K, M);
    const int nb_hb = K / 32;
    for (int m = 0; m < M; ++m) {
        const uint16_t * xm = xh.data() + (int64_t) m * K;
        for (int r = 0; r < R; ++r) {
            const uint32_t * c_row = (const uint32_t *) (wp + (int64_t) r * (K / 2));
            const uint16_t * s_row = (const uint16_t *) (wp + (int64_t) R * (K / 2) + (int64_t) r * (K / 16));
            float acc = 0.0f;
            for (int hb = 0; hb < nb_hb; ++hb) {
                uint16_t a0_lo = 0, a0_hi = 0, a1_lo = 0, a1_hi = 0;
                const uint16_t * x_hb = xm + hb * 32;
                for (int t = 0; t < 4; ++t) {
                    const uint32_t w = c_row[hb * 4 + t];
                    uint32_t h0, h1, h2, h3;
                    nvfp4p_unpack_sb0(w, h0, h1);
                    nvfp4p_unpack_sb1(w, h2, h3);
                    a0_lo = fp16_fma((uint16_t)(h0 & 0xFFFFu), x_hb[2*t],      a0_lo);
                    a0_hi = fp16_fma((uint16_t)(h0 >> 16),     x_hb[2*t + 1],  a0_hi);
                    a0_lo = fp16_fma((uint16_t)(h1 & 0xFFFFu), x_hb[2*t + 8],  a0_lo);
                    a0_hi = fp16_fma((uint16_t)(h1 >> 16),     x_hb[2*t + 9],  a0_hi);
                    a1_lo = fp16_fma((uint16_t)(h2 & 0xFFFFu), x_hb[16 + 2*t],     a1_lo);
                    a1_hi = fp16_fma((uint16_t)(h2 >> 16),     x_hb[16 + 2*t + 1], a1_hi);
                    a1_lo = fp16_fma((uint16_t)(h3 & 0xFFFFu), x_hb[16 + 2*t + 8], a1_lo);
                    a1_hi = fp16_fma((uint16_t)(h3 >> 16),     x_hb[16 + 2*t + 9], a1_hi);
                }
                const uint16_t sc = s_row[hb];
                const float d0 = nvfp4p_ue4m3_to_fp32_p14(sc);
                const float d1 = nvfp4p_ue4m3_to_fp32_p14(sc >> 8);
                acc += std::fmaf(d1, fp16_to_fp32(a1_lo) + fp16_to_fp32(a1_hi),
                                 d0 * (fp16_to_fp32(a0_lo) + fp16_to_fp32(a0_hi)));
            }
            y[(int64_t) m * R + r] = acc * (ws * inv_sx[m]);
        }
    }
}

// Exact lane-level simulation of k_nvfp4p_dense_hmma (XOR-swizzled SMEM + HMMA.16816.F32.F16 fragment mapping!)
static void matmul_planar_hmma(const uint8_t * wp, const float * x, float * y, int R, int K, int M, float ws) {
    std::vector<uint16_t> xh;
    std::vector<float> inv_sx;
    convert_x_scaled_f16(x, xh, inv_sx, K, M);
    const int nk = K / 64;
    for (int slab = 0; slab < R / 16; ++slab) {
        const int row0 = slab * 16;
        // Accumulate [16][M] in FP32
        std::vector<float> acc(16 * M, 0.0f);
        for (int kc = 0; kc < nk; ++kc) {
            // Simulate cp.async16 XOR-swizzled SMEM staging
            uint32_t smem_c[16][8]; // 16 rows x 2 swizzled uint4 (8 uint32)
            uint32_t smem_s[16];
            for (int r = 0; r < 16; ++r) {
                for (int hb = 0; hb < 2; ++hb) {
                    const int sw = hb ^ ((r >> 2) & 1);
                    const uint32_t * src = (const uint32_t *) (wp + (int64_t) (row0 + r) * (K / 2) + (int64_t) (kc * 2 + hb) * 16);
                    for (int t = 0; t < 4; ++t) smem_c[r][sw * 4 + t] = src[t];
                }
                std::memcpy(&smem_s[r], wp + (int64_t) R * (K / 2) + (int64_t) (row0 + r) * (K / 16) + kc * 4, 4);
            }
            // Simulate 32 lanes (g=0..7, t=0..3) unpacking A-fragments & issuing HMMA.16816.F32.F16
            for (int hb = 0; hb < 2; ++hb) {
                for (int sb_in_hb = 0; sb_in_hb < 2; ++sb_in_hb) {
                    // Build 16x16 A matrix directly from lane (g,t)'s unpacked a0, a1, a2, a3!
                    uint16_t A[16][16];
                    float d_row[16];
                    for (int g = 0; g < 8; ++g) {
                        const int sw = hb ^ ((g >> 2) & 1);
                        d_row[g]     = nvfp4p_ue4m3_to_fp32_p14(smem_s[g]     >> (16 * hb + 8 * sb_in_hb));
                        d_row[g + 8] = nvfp4p_ue4m3_to_fp32_p14(smem_s[g + 8] >> (16 * hb + 8 * sb_in_hb));
                        for (int t = 0; t < 4; ++t) {
                            const uint32_t vg = smem_c[g][sw * 4 + t];
                            const uint32_t vh = smem_c[g + 8][sw * 4 + t];
                            uint32_t a0, a2, a1, a3;
                            if (sb_in_hb == 0) {
                                nvfp4p_unpack_sb0(vg, a0, a2);
                                nvfp4p_unpack_sb0(vh, a1, a3);
                            } else {
                                nvfp4p_unpack_sb1(vg, a0, a2);
                                nvfp4p_unpack_sb1(vh, a1, a3);
                            }
                            // Exact mma.m16n8k16 A-fragment mapping:
                            A[g    ][2*t    ] = (uint16_t) (a0 & 0xFFFFu);
                            A[g    ][2*t + 1] = (uint16_t) (a0 >> 16);
                            A[g + 8][2*t    ] = (uint16_t) (a1 & 0xFFFFu);
                            A[g + 8][2*t + 1] = (uint16_t) (a1 >> 16);
                            A[g    ][2*t + 8] = (uint16_t) (a2 & 0xFFFFu);
                            A[g    ][2*t + 9] = (uint16_t) (a2 >> 16);
                            A[g + 8][2*t + 8] = (uint16_t) (a3 & 0xFFFFu);
                            A[g + 8][2*t + 9] = (uint16_t) (a3 >> 16);
                        }
                    }
                    const int k_off = kc * 64 + hb * 32 + sb_in_hb * 16;
                    for (int n = 0; n < M; ++n) {
                        for (int r = 0; r < 16; ++r) {
                            float p = 0.0f;
                            for (int kk = 0; kk < 16; ++kk) {
                                p = std::fmaf(fp16_to_fp32(A[r][kk]), fp16_to_fp32(xh[(int64_t) n * K + k_off + kk]), p);
                            }
                            acc[r * M + n] = std::fmaf(p, d_row[r], acc[r * M + n]);
                        }
                    }
                }
            }
        }
        for (int n = 0; n < M; ++n) {
            const float sc = ws * inv_sx[n];
            for (int r = 0; r < 16; ++r) {
                y[(int64_t) n * R + row0 + r] = acc[r * M + n] * sc;
            }
        }
    }
}

// =====================================================================================================================
// Minimal GGUF reader for real Inkling-2-Mini-NVFP4-exact.gguf slices
// =====================================================================================================================
struct gguf_tensor_info {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t type;
    uint64_t offset;
};

static bool load_gguf_index(const std::string & path, uint64_t & data_start, std::vector<gguf_tensor_info> & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    auto rd = [&](void * p, size_t n) { f.read((char *) p, n); };
    char magic[4]; uint32_t ver; uint64_t nt, nkv;
    rd(magic, 4); rd(&ver, 4); rd(&nt, 8); rd(&nkv, 8);
    if (std::memcmp(magic, "GGUF", 4) != 0) return false;
    auto rd_str = [&]() {
        uint64_t n; rd(&n, 8);
        std::string s(n, '\0');
        rd(s.data(), n);
        return s;
    };
    std::function<void(uint32_t)> skip_val = [&](uint32_t vt) {
        if (vt == 0 || vt == 1 || vt == 7) f.seekg(1, std::ios::cur);
        else if (vt == 2 || vt == 3) f.seekg(2, std::ios::cur);
        else if (vt == 4 || vt == 5 || vt == 6) f.seekg(4, std::ios::cur);
        else if (vt == 10 || vt == 11 || vt == 12) f.seekg(8, std::ios::cur);
        else if (vt == 8) (void) rd_str();
        else if (vt == 9) {
            uint32_t at; uint64_t al; rd(&at, 4); rd(&al, 8);
            for (uint64_t i = 0; i < al; ++i) skip_val(at);
        }
    };
    for (uint64_t i = 0; i < nkv; ++i) {
        (void) rd_str();
        uint32_t vt; rd(&vt, 4);
        skip_val(vt);
    }
    out.reserve(nt);
    for (uint64_t i = 0; i < nt; ++i) {
        gguf_tensor_info info;
        info.name = rd_str();
        uint32_t nd; rd(&nd, 4);
        info.ne.resize(nd);
        rd(info.ne.data(), nd * 8);
        rd(&info.type, 4);
        rd(&info.offset, 8);
        out.push_back(std::move(info));
    }
    const uint64_t pos = (uint64_t) f.tellg();
    data_start = (pos + 31u) & ~31ull;
    return true;
}

static double rel_rms(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) a[i] * (double) a[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

int main() {
    printf("=== Option 2: Planar 16B-Aligned NVFP4 + Zero-LUT Subnormal-Scale FP16x2 CPU Verification ===\n\n");

    // 1. 16/16 E2M1 subnormal FP16 bit-exactness
    {
        int bad = 0;
        for (uint32_t q = 0; q < 16; ++q) {
            const uint16_t h = (uint16_t) (((q >> 3) << 15) | ((q & 7u) << 9));
            const float got = fp16_to_fp32(h);
            const float exp = k_e2m1[q] * std::ldexp(1.0f, -14);
            if (std::memcmp(&got, &exp, 4) != 0) {
                printf("FAIL E2M1 q=%u: got=%g exp=%g\n", q, got, exp);
                bad++;
            }
        }
        printf("[TEST 1] 16/16 E2M1 -> FP16 subnormal-scale bit-exact (incl. -0.0, +-0.5, +-6.0): %s (%d failures)\n",
               bad == 0 ? "PASS" : "FAIL", bad);
        if (bad) return 1;
    }

    // 2. 128/128 UE4M3*2^14 bit-exactness & 127x16 = 2032 scale*nibble products
    {
        int bad_sc = 0, bad_prod = 0;
        for (uint32_t s = 0; s < 128; ++s) {
            const float got = nvfp4p_ue4m3_to_fp32_p14(s);
            const float exp = ref_ue4m3_true((uint8_t) s) * 16384.0f;
            if (std::memcmp(&got, &exp, 4) != 0) {
                printf("FAIL UE4M3 s=0x%02x: got=%g exp=%g\n", s, got, exp);
                bad_sc++;
            }
        }
        for (uint32_t s = 0; s < 127; ++s) {
            const float d14 = nvfp4p_ue4m3_to_fp32_p14(s);
            const float dr  = ref_ue4m3_true((uint8_t) s);
            for (uint32_t q = 0; q < 16; ++q) {
                const uint16_t h = (uint16_t) (((q >> 3) << 15) | ((q & 7u) << 9));
                const float got = fp16_to_fp32(h) * d14;
                const float exp = k_e2m1[q] * dr;
                if (got != exp || !std::isfinite(got)) {
                    printf("FAIL prod s=0x%02x q=%u: got=%g exp=%g\n", s, q, got, exp);
                    bad_prod++;
                }
            }
        }
        printf("[TEST 2] 128/128 Zero-LUT UE4M3*2^14 bit-exact: %s; 2032/2032 scale*nibble products exact: %s\n",
               bad_sc == 0 ? "PASS" : "FAIL", bad_prod == 0 ? "PASS" : "FAIL");
        if (bad_sc || bad_prod) return 1;
    }

    // 3. Exhaustive 65,536-entry bijective check of nvfp4p_pack_half16 / unpack_sb0 / unpack_sb1
    {
        int bad = 0;
        for (uint32_t a = 0; a < 16; ++a)
        for (uint32_t b = 0; b < 16; ++b)
        for (uint32_t c = 0; c < 16; ++c)
        for (uint32_t d = 0; d < 16; ++d) {
            const uint16_t lo = nvfp4p_pack_half16(a, b, c, d);
            const uint16_t hi = nvfp4p_pack_half16(d, c, b, a);
            const uint32_t w = (uint32_t) lo | ((uint32_t) hi << 16);
            uint32_t h0, h1, h2, h3;
            nvfp4p_unpack_sb0(w, h0, h1);
            nvfp4p_unpack_sb1(w, h2, h3);
            auto exp16 = [](uint32_t q) -> uint16_t { return (uint16_t) (((q >> 3) << 15) | ((q & 7u) << 9)); };
            if ((h0 & 0xFFFFu) != exp16(a) || (h0 >> 16) != exp16(d) ||
                (h1 & 0xFFFFu) != exp16(b) || (h1 >> 16) != exp16(c) ||
                (h2 & 0xFFFFu) != exp16(c) || (h2 >> 16) != exp16(b) ||
                (h3 & 0xFFFFu) != exp16(d) || (h3 >> 16) != exp16(a)) {
                bad++;
            }
            uint32_t ra, rb, rc, rd;
            nvfp4p_unpack_half16(lo, ra, rb, rc, rd);
            if (ra != a || rb != b || rc != c || rd != d) bad++;
        }
        printf("[TEST 3] Exhaustive 65,536/65,536 bit-pack + Zero-LUT sb0/sb1 unpack + inverse round-trip: %s (%d failures)\n",
               bad == 0 ? "PASS" : "FAIL", bad);
        if (bad) return 1;
    }

    // 4. Real Inkling-2-Mini-NVFP4-exact.gguf verification across M = 1, 4, 8, 16, 32 + extreme dynamic ranges!
    const std::string gguf_path = "/mnt/data/inkling2/Inkling-2-Mini-NVFP4-exact.gguf";
    uint64_t data_start = 0;
    std::vector<gguf_tensor_info> tensors;
    if (!load_gguf_index(gguf_path, data_start, tensors)) {
        printf("ERROR: could not open %s\n", gguf_path.c_str());
        return 1;
    }
    auto find_t = [&](const std::string & name) -> const gguf_tensor_info * {
        for (const auto & t : tensors) if (t.name == name) return &t;
        return nullptr;
    };

    std::ifstream gf(gguf_path, std::ios::binary);
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    struct SliceSpec { const char * wname; const char * sname; int K; int R_slice; int expert; };
    const SliceSpec slices[] = {
        { "blk.0.ffn_gate_up_exps.weight",  "blk.0.ffn_gate_up_exps.scale",  2304, 128, 0 },
        { "blk.0.ffn_down_exps.weight",     "blk.0.ffn_down_exps.scale",     1152, 128, 0 },
        { "blk.10.ffn_gate_up_exps.weight", "blk.10.ffn_gate_up_exps.scale", 2304, 128, 37 },
        { "blk.19.ffn_down_exps.weight",    "blk.19.ffn_down_exps.scale",    1152, 128, 113 },
    };

    printf("\n[TEST 4] Real Inkling-2-Mini-NVFP4-exact.gguf weights (round-trip + HFMA2 + HMMA.16816 vs FP64 ref & Q8_1 baseline):\n");
    for (const auto & sl : slices) {
        const auto * wt = find_t(sl.wname);
        const auto * st = find_t(sl.sname);
        if (!wt || !st) { printf("Missing tensor %s\n", sl.wname); return 1; }
        const int64_t K = sl.K, R_full = (int64_t) wt->ne[1], R = sl.R_slice;
        const int64_t row_bytes = (K / 64) * 36;
        const int64_t exp_bytes = R_full * row_bytes;
        std::vector<uint8_t> raw((size_t) R * row_bytes);
        gf.seekg((std::streamoff) (data_start + wt->offset + (uint64_t) sl.expert * (uint64_t) exp_bytes));
        gf.read((char *) raw.data(), (std::streamsize) raw.size());

        float exp_scale = 1.0f;
        gf.seekg((std::streamoff) (data_start + st->offset + (uint64_t) sl.expert * 4));
        gf.read((char *) &exp_scale, 4);

        // Verify repack -> unpack lossless round-trip on real GGUF bytes
        std::vector<uint8_t> planar(raw.size()), roundtrip(raw.size());
        repack_planar_cpu(raw.data(), planar.data(), K, R, 1);
        unpack_planar_cpu(planar.data(), roundtrip.data(), K, R, 1);
        const bool rt_ok = (std::memcmp(raw.data(), roundtrip.data(), raw.size()) == 0);
        if (!rt_ok) { printf("FAIL roundtrip on %s\n", sl.wname); return 1; }

        // Test M = 1, 4, 8, 16, 32
        printf("  Tensor %-32s (e=%3d, K=%4lld, R=%3lld, s=%.4g) | roundtrip=EXACT\n",
               sl.wname, sl.expert, (long long) K, (long long) R, exp_scale);
        for (int M : {1, 4, 8, 16, 32}) {
            std::vector<float> x((size_t) M * K);
            for (float & v : x) v = nd(rng);
            std::vector<float> y_ref((size_t) M * R), y_q8((size_t) M * R), y_hfma2((size_t) M * R), y_hmma((size_t) M * R);
            matmul_ref_f64(raw.data(), x.data(), y_ref.data(), (int) R, (int) K, M, exp_scale);
            matmul_q8_1_dp4a(raw.data(), x.data(), y_q8.data(), (int) R, (int) K, M, exp_scale);
            matmul_planar_hfma2(planar.data(), x.data(), y_hfma2.data(), (int) R, (int) K, M, exp_scale);
            matmul_planar_hmma(planar.data(), x.data(), y_hmma.data(), (int) R, (int) K, M, exp_scale);
            const double e_q8    = rel_rms(y_ref, y_q8);
            const double e_hfma2 = rel_rms(y_ref, y_hfma2);
            const double e_hmma  = rel_rms(y_ref, y_hmma);
            printf("    M=%2d: rel_rms vs FP64 -> Q8_1_dp4a=%.4e | Planar_HFMA2=%.4e (%.1fx better) | Planar_HMMA=%.4e (%.1fx better)\n",
                   M, e_q8, e_hfma2, e_q8 / std::max(e_hfma2, 1e-12), e_hmma, e_q8 / std::max(e_hmma, 1e-12));
            if (e_hfma2 > 5e-3 || e_hmma > 5e-3) {
                printf("FAIL accuracy threshold!\n");
                return 1;
            }
        }
    }

    // 5. Extreme activation dynamic range stress test (zero overflow / underflow / NaN check)
    {
        const auto * wt = find_t("blk.0.ffn_gate_up_exps.weight");
        const int K = 2304, R = 64;
        const int64_t row_bytes = (K / 64) * 36;
        std::vector<uint8_t> raw((size_t) R * row_bytes), planar((size_t) R * row_bytes);
        gf.seekg((std::streamoff) (data_start + wt->offset));
        gf.read((char *) raw.data(), (std::streamsize) raw.size());
        repack_planar_cpu(raw.data(), planar.data(), K, R, 1);

        printf("\n[TEST 5] Extreme activation dynamic range stress test (Planar HFMA2 & HMMA.16816):\n");
        const float scales[] = { 0.0f, 1e-10f, 1e-4f, 1.0f, 1e+4f, 1e+10f };
        for (float mag : scales) {
            std::vector<float> x(K);
            for (float & v : x) v = nd(rng) * mag;
            if (mag == 1.0f) { x[0] = 1000.0f; x[17] = -1000.0f; } // outlier spike!
            std::vector<float> y_ref(R), y_hfma2(R), y_hmma(R);
            matmul_ref_f64(raw.data(), x.data(), y_ref.data(), R, K, 1, 1.0f);
            matmul_planar_hfma2(planar.data(), x.data(), y_hfma2.data(), R, K, 1, 1.0f);
            matmul_planar_hmma(planar.data(), x.data(), y_hmma.data(), R, K, 1, 1.0f);
            bool finite = true;
            for (int r = 0; r < R; ++r) {
                if (!std::isfinite(y_hfma2[r]) || !std::isfinite(y_hmma[r])) finite = false;
            }
            const double eh = rel_rms(y_ref, y_hfma2);
            const double em = rel_rms(y_ref, y_hmma);
            printf("  |x|~%-8.1e%s: finite=%s  HFMA2 rel_rms=%.4e  HMMA rel_rms=%.4e\n",
                   mag, (mag == 1.0f ? " (+1000 spike)" : "              "),
                   finite ? "YES" : "NO", eh, em);
            if (!finite || (mag > 0.0f && (eh > 5e-3 || em > 5e-3))) return 1;
        }
    }

    printf("\nALL CPU VERIFICATION TESTS PASSED!\n");
    return 0;
}
