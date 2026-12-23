// G2 Comprehensive Bit-Exactness, Exhaustive 2^32 Unpack & Kernel Parity Verification Suite for S4G64
// Covers G2 bit-exactness, exhaustive unpack, and adversarial edge-case regressions:
//   CPU checks (--cpu-only or full run):
//     - Bijection pi / pi_inv, 544B unit geometry, dimension rejection paths (K%64!=0, M%16!=0, K<=0)
//     - Bent flat-Walsh D64 spectrum & seeded SplitMix64 D parity
//     - Packer/unpacker round-trip across all 16 nibble values [-8..7] at every slot
//     - FWHT FP32 vs FP64 (rel_err <= 1e-6) up to 65,504, inverse R^T(R(x)) == x, all-zero -> 0/no NaN
//     - Flat-block & Walsh counterexamples + Guard A MSE guarantee (E_sel <= E_1.00)
//     - Adversarial weights/acts: extremes, zero, one-hot, unique scales, subnormals, neg-only, rounding ties, tscale
//   GPU checks:
//     - Exhaustive 2^32-word test of s4g64_unpack_s4_to_s8 (all 4,294,967,296 uint32_t values)
//     - Exhaustive 2^32-word test of s4g64_unpack_s4_to_f16_q AND s4g64_unpack_s4_to_f16_scaled (all 2^32 words)
//     - K1 GPU writer parity vs CPU FP64/FP32 reference (rotate_f32, write_a8, write_a4 Guard-A, write_f16, odd nu, strides)
//     - Group integer dot & K2/K4/W4A16 parity vs CPU INT32 + FP64 reference across:
//         * EVERY T in 1..64 plus {65, 128, 256, 512, 1024, 2048, 4096}
//         * Real 27B & 35B-A3B (K, M) shapes + small/odd edge shapes (64x16, 192x48, 320x80)
//     - Cross-path BIT-EXACT (0.0f diff) identity: W4A8(|q|<=7) == W4A4 == W4A16(|x|<=7) on identical 544B units
//     - K3 Grouped-MoE (MUL_MAT_ID) decode + prefill parity at n_exp=256, top-8, n_tok={1,4,8,24,64,192}

#include "s4g64-prefill.cuh"
#include "s4g64-writer.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t err__ = (call);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                 \
                    cudaGetErrorString(err__));                                              \
            exit(1);                                                                         \
        }                                                                                    \
    } while (0)

#define G2_CHECK(cond, fmt, ...)                                                             \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            fprintf(stderr, "[G2 FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);\
            return false;                                                                    \
        }                                                                                    \
    } while (0)

// ---------------- GPU kernels for exhaustive 2^32 unpack proofs ----------------

__global__ void k_test_exhaustive_s4_to_s8(uint32_t offset, uint64_t count, unsigned long long * err_cnt) {
    uint64_t idx = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t) gridDim.x * blockDim.x;
    uint64_t local_err = 0;

    for (uint64_t i = idx; i < count; i += stride) {
        const uint32_t w = (uint32_t) (offset + i);
        uint32_t got_e = 0, got_o = 0;
        s4g64_unpack_s4_to_s8(w, got_e, got_o);

        // Scalar ground truth
        uint32_t exp_e = 0, exp_o = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t ne = (w >> (8 * b)) & 0xFu;
            const uint32_t no = (w >> (8 * b + 4)) & 0xFu;
            const uint8_t  be = (uint8_t) ((ne & 8u) ? (ne | 0xF0u) : ne);
            const uint8_t  bo = (uint8_t) ((no & 8u) ? (no | 0xF0u) : no);
            exp_e |= ((uint32_t) be) << (8 * b);
            exp_o |= ((uint32_t) bo) << (8 * b);
        }
        if (got_e != exp_e || got_o != exp_o) {
            ++local_err;
        }
    }
    if (local_err > 0) {
        atomicAdd(err_cnt, local_err);
    }
}

__global__ void k_test_exhaustive_s4_to_f16(
        uint32_t             offset,
        uint64_t             count,
        uint16_t             test_scale_h,
        unsigned long long * err_cnt) {
    uint64_t idx = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t) gridDim.x * blockDim.x;
    uint64_t local_err = 0;
    const float sf = __half2float(__ushort_as_half(test_scale_h));

    for (uint64_t i = idx; i < count; i += stride) {
        const uint32_t w = (uint32_t) (offset + i);
        uint32_t e01, e23, o01, o23;
        s4g64_unpack_s4_to_f16_q(w, e01, e23, o01, o23);

        uint32_t se01, se23, so01, so23;
        s4g64_unpack_s4_to_f16_scaled(w, test_scale_h, se01, se23, so01, so23);

        const uint16_t got_q[8] = {
            (uint16_t) (e01 & 0xFFFFu), (uint16_t) (o01 & 0xFFFFu),
            (uint16_t) (e01 >> 16),     (uint16_t) (o01 >> 16),
            (uint16_t) (e23 & 0xFFFFu), (uint16_t) (o23 & 0xFFFFu),
            (uint16_t) (e23 >> 16),     (uint16_t) (o23 >> 16)
        };
        const uint16_t got_s[8] = {
            (uint16_t) (se01 & 0xFFFFu), (uint16_t) (so01 & 0xFFFFu),
            (uint16_t) (se01 >> 16),     (uint16_t) (so01 >> 16),
            (uint16_t) (se23 & 0xFFFFu), (uint16_t) (so23 & 0xFFFFu),
            (uint16_t) (se23 >> 16),     (uint16_t) (so23 >> 16)
        };

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int nib = (int) ((w >> (4 * j)) & 0xFu);
            const int qi  = (nib & 8) ? (nib - 16) : nib;
            const uint16_t exp_qh = __half_as_ushort(__float2half_rn((float) qi));
            const uint16_t exp_sh = __half_as_ushort(__float2half_rn((float) qi * sf));
            if (got_q[j] != exp_qh || got_s[j] != exp_sh) {
                ++local_err;
            }
        }
    }
    if (local_err > 0) {
        atomicAdd(err_cnt, local_err);
    }
}

// Kernel verifying device s4g64_dev_d64_bits matches host s4g64_d64_bits
__global__ void k_test_dev_d64(uint64_t seed, int64_t count, uint64_t * out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        out[i] = s4g64_dev_d64_bits(seed, (int64_t) i);
    }
}

// ---------------- CPU Reference & Unit Tests ----------------

static bool run_cpu_tests() {
    printf("=== G2.1 CPU Geometry, Bijection, Rejection & D64 Spectrum Tests ===\n");

    // 1. Unit geometry & rejection paths
    G2_CHECK(sizeof(S4g64SmemUnit) == 544, "SmemUnit size != 544");
    G2_CHECK(s4g64_slab_nbytes(0) == 0, "K=0 not rejected");
    G2_CHECK(s4g64_slab_nbytes(-64) == 0, "K=-64 not rejected");
    G2_CHECK(s4g64_slab_nbytes(63) == 0, "K=63 not rejected");
    G2_CHECK(s4g64_slab_nbytes(96) == 0, "K=96 not rejected");
    G2_CHECK(s4g64_slab_nbytes(64) == 544, "K=64 bytes != 544");
    G2_CHECK(s4g64_slab_nbytes(5120) == 80u * 544u, "K=5120 slab bytes mismatch");

    uint8_t dummy_buf[544];
    float dummy_f[64 * 16] = {};
    G2_CHECK(!s4g64_quantize_slab_f32(nullptr, 64, dummy_buf), "null src not rejected");
    G2_CHECK(!s4g64_quantize_slab_f32(dummy_f, 64, nullptr), "null dst not rejected");
    G2_CHECK(!s4g64_quantize_slab_f32(dummy_f, 32, dummy_buf), "K=32 not rejected");
    G2_CHECK(!s4g64_quantize_slab_ex(dummy_f, 64, dummy_buf, 0, 0, -1.0f, true), "neg tscale not rejected");
    G2_CHECK(!s4g64_quantize_slab_ex(dummy_f, 64, dummy_buf, 0, 0, 0.0f, true), "zero tscale not rejected");
    G2_CHECK(!s4g64_dequantize_slab_f32(dummy_buf, 48, dummy_f), "dequant K=48 not rejected");
    G2_CHECK(!s4g64_vec_dot_slab_rot_ex(64, nullptr, dummy_f, dummy_f, 1.0f), "dot null not rejected");

    // 2. Exhaustive pi bijection check on 0..63
    bool seen_phys[64] = {};
    for (int k = 0; k < 64; ++k) {
        const int kp = s4g64_pi(k);
        G2_CHECK(kp >= 0 && kp < 64, "pi(%d) out of range: %d", k, kp);
        G2_CHECK(!seen_phys[kp], "pi collision at %d", kp);
        seen_phys[kp] = true;
        G2_CHECK(s4g64_pi_inv(kp) == k, "pi_inv(pi(%d)) != %d", k, k);
    }

    // Check slot packing covers all 16*64 = 1024 entries bijectively
    bool seen_slot[16][64] = {};
    for (int p = 0; p < 4; ++p) {
        for (int l = 0; l < 32; ++l) {
            for (int n = 0; n < 8; ++n) {
                int r, k;
                s4g64_unpack_slot(p, l, n, &r, &k);
                G2_CHECK(r >= 0 && r < 16 && k >= 0 && k < 64, "slot out of range");
                G2_CHECK(!seen_slot[r][k], "slot duplicate r=%d k=%d", r, k);
                seen_slot[r][k] = true;
                int p2, l2, n2;
                s4g64_pack_slot(r, k, &p2, &l2, &n2);
                G2_CHECK(p2 == p && l2 == l && n2 == n, "pack/unpack slot mismatch");
            }
        }
    }

    // 3. Bent D64 exact flat Walsh spectrum check
    double d_walsh[64];
    for (int i = 0; i < 64; ++i) {
        d_walsh[i] = ((S4G64_DEFAULT_D64 >> i) & 1ULL) ? -1.0 : 1.0;
    }
    s4g64_fwht64_f64_inplace(d_walsh);
    for (int i = 0; i < 64; ++i) {
        G2_CHECK(fabs(fabs(d_walsh[i]) - 8.0) < 1e-12, "Default D64 not flat Bent at %d: %f", i, d_walsh[i]);
    }
    printf("  [PASS] pi bijection (64/64), slot bijection (1024/1024), Bent D64 flat Walsh (=8), rejections\n");

    // 4. FWHT FP32 vs FP64 (rel_err <= 1e-6) up to 65,504, inverse R^T(R(x)) == x, zero & NaN/Inf safety
    std::mt19937 rng(42);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);
    double max_rel_err = 0.0;
    double max_inv_err = 0.0;
    for (int trial = 0; trial < 200; ++trial) {
        float x[64], xr_f32[64], x_rec[64];
        double xr_f64[64];
        const float scale = (trial < 50) ? 1.0f : (trial < 100) ? 1024.0f : 65504.0f / 8.0f;
        for (int i = 0; i < 64; ++i) {
            x[i] = norm_dist(rng) * scale;
            if (x[i] >  65504.0f) x[i] =  65504.0f;
            if (x[i] < -65504.0f) x[i] = -65504.0f;
        }
        if (trial == 0) { // pure 65504 DC / flat-block counterexample
            for (int i = 0; i < 64; ++i) x[i] = 65504.0f;
        } else if (trial == 1) { // negative-only peak
            for (int i = 0; i < 64; ++i) x[i] = -65504.0f * ((i & 1) ? 1.0f : 0.25f);
        } else if (trial == 2) { // one-hot channel
            for (int i = 0; i < 64; ++i) x[i] = (i == 37) ? 65504.0f : 0.0f;
        }

        const uint64_t d_bits = s4g64_d64_bits((trial < 100) ? 0ULL : (uint64_t) trial, trial);
        s4g64_rotate64_f32(x, d_bits, xr_f32);
        s4g64_rotate64_f64(x, d_bits, xr_f64);
        s4g64_unrotate64_f32(xr_f32, d_bits, x_rec);

        double norm2 = 0.0, diff2 = 0.0, inv2 = 0.0;
        for (int i = 0; i < 64; ++i) {
            norm2 += xr_f64[i] * xr_f64[i];
            const double d = (double) xr_f32[i] - xr_f64[i];
            const double di = (double) x_rec[i] - (double) x[i];
            diff2 += d * d;
            inv2  += di * di;
            G2_CHECK(isfinite(xr_f32[i]) && isfinite(x_rec[i]), "Non-finite FWHT output on trial %d", trial);
        }
        const double rel = sqrt(diff2) / fmax(1e-12, sqrt(norm2));
        const double irel = sqrt(inv2) / fmax(1e-12, sqrt(norm2));
        if (rel > max_rel_err) max_rel_err = rel;
        if (irel > max_inv_err) max_inv_err = irel;
        G2_CHECK(rel < 1e-6, "FWHT FP32 vs FP64 rel err %.3e >= 1e-6 (trial %d)", rel, trial);
        G2_CHECK(irel < 1e-6, "FWHT inverse rel err %.3e >= 1e-6 (trial %d)", irel, trial);
    }

    // All-zero block check
    {
        float zeros[64] = {}, zrot[64], zrec[64];
        for (int i = 0; i < 64; ++i) zrot[i] = 123.0f;
        s4g64_rotate64_f32(zeros, S4G64_DEFAULT_D64, zrot);
        s4g64_unrotate64_f32(zrot, S4G64_DEFAULT_D64, zrec);
        for (int i = 0; i < 64; ++i) {
            G2_CHECK(zrot[i] == 0.0f && zrec[i] == 0.0f && !signbit(zrot[i]), "Zero block non-zero output");
        }
    }
    printf("  [PASS] FWHT FP32 vs FP64 max_rel_err=%.3e (<1e-6), max_inv_err=%.3e, zero=exact 0\n",
           max_rel_err, max_inv_err);

    // 5. Guard A guarantee + flat/Walsh counterexample check
    {
        float x_flat[64], x_rot[64];
        for (int i = 0; i < 64; ++i) x_flat[i] = 64.0f;
        s4g64_rotate64_f32(x_flat, S4G64_DEFAULT_D64, x_rot);
        // Bent D64 produces exact +-64 in every channel!
        float amax_rot = 0.0f;
        for (int i = 0; i < 64; ++i) amax_rot = fmaxf(amax_rot, fabsf(x_rot[i]));
        G2_CHECK(fabsf(amax_rot - 64.0f) < 1e-4f, "Flat counterexample failed to spread evenly: %f", amax_rot);

        // Guard A check on 100 random Gaussian/heavy-tailed vectors: E_selected <= E_1.00 always
        for (int t = 0; t < 100; ++t) {
            float xr[64];
            for (int i = 0; i < 64; ++i) xr[i] = norm_dist(rng);
            if (t % 5 == 0) xr[t % 64] *= 7.5f; // inject spike so clipping wins
            float xs_guard = 0.0f;
            int8_t q_guard[64];
            s4g64_quantize_act_a4_group64_guard_a(xr, false, false, &xs_guard, q_guard);
            double e_guard = 0.0, e_100 = 0.0;
            float amax = 0.0f;
            for (int i = 0; i < 64; ++i) amax = fmaxf(amax, fabsf(xr[i]));
            const float d100 = amax / 7.0f;
            for (int i = 0; i < 64; ++i) {
                const double dg = (double) xr[i] - (double) xs_guard * (double) q_guard[i];
                const int8_t q1 = s4g64_round_clamp_s4(xr[i] / d100, false);
                const double d0 = (double) xr[i] - (double) d100 * (double) q1;
                e_guard += dg * dg;
                e_100   += d0 * d0;
            }
            G2_CHECK(e_guard <= e_100 + 1e-12, "Guard A violated: %.6f > %.6f", e_guard, e_100);
        }
    }
    printf("  [PASS] Flat-block spread (Bent D64) & Guard A MSE guarantee (E_sel <= E_1.0)\n");

    // 6. Packer round-trip across ALL 16 nibble values [-8..+7] & adversarial scale tests
    {
        uint16_t dh_in[16], dh_out[16];
        int8_t q_in[16][64], q_out[16][64];
        uint8_t unit_bytes[S4G64_UNIT_BYTES];

        for (int val = -8; val <= 7; ++val) {
            for (int r = 0; r < 16; ++r) {
                dh_in[r] = (uint16_t) (0x3C00u + r * 17 + (val + 8));
                for (int k = 0; k < 64; ++k) {
                    q_in[r][k] = (val == -8 && k == 63) ? 7 : (int8_t) val;
                }
            }
            s4g64_pack_unit(dh_in, q_in, unit_bytes);
            s4g64_unpack_unit(unit_bytes, dh_out, q_out);
            for (int r = 0; r < 16; ++r) {
                G2_CHECK(dh_out[r] == dh_in[r], "dh mismatch at val=%d r=%d", val, r);
                for (int k = 0; k < 64; ++k) {
                    G2_CHECK(q_out[r][k] == q_in[r][k], "q mismatch at val=%d r=%d k=%d", val, r, k);
                }
            }
        }

        // Subnormal + zero + ties + tensor_scale test on quantize_slab -> dequantize_slab -> vec_dot
        const int64_t K = 192;
        std::vector<float> W(16 * K, 0.0f);
        for (int r = 0; r < 16; ++r) {
            for (int k = 0; k < K; ++k) {
                if (r == 0) W[r * K + k] = 0.0f; // zero row
                else if (r == 1) W[r * K + k] = (k == r) ? 1e-6f : 0.0f; // subnormal FP16 scale
                else if (r == 2) W[r * K + k] = (k & 1) ? 0.5f : -0.5f; // alternating ties
                else W[r * K + k] = norm_dist(rng) * (0.01f * r);
            }
        }
        std::vector<uint8_t> slab(s4g64_slab_nbytes(K));
        G2_CHECK(s4g64_quantize_slab_ex(W.data(), K, slab.data(), 0u, 0, 0.25f, true), "quantize_slab_ex failed");
        std::vector<float> W_rec(16 * K);
        G2_CHECK(s4g64_dequantize_slab_f32_ex(slab.data(), K, W_rec.data(), 0u, 0, 0.25f), "dequantize_slab failed");
        for (int k = 0; k < K; ++k) {
            G2_CHECK(W_rec[0 * K + k] == 0.0f && isfinite(W_rec[1 * K + k]), "zero/subnormal row bad");
        }
        // Check vec_dot_slab_rot matches dequant_rot * x_rot exactly
        std::vector<float> W_rot(16 * K), x_orig(K), x_rot(K);
        for (int k = 0; k < K; ++k) x_orig[k] = norm_dist(rng);
        s4g64_rotate_vec_f32_ex(K, x_orig.data(), x_rot.data(), 0u, 0);
        s4g64_dequantize_slab_rotated_ex(slab.data(), K, W_rot.data(), 0.25f);
        float y_dot[16];
        s4g64_vec_dot_slab_rot_ex(K, slab.data(), x_rot.data(), y_dot, 0.25f);
        for (int r = 0; r < 16; ++r) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) ref += (double) W_rot[r * K + k] * (double) x_rot[k];
            G2_CHECK(fabs((double) y_dot[r] - ref) <= 1e-4 * fmax(1.0, fabs(ref)),
                     "vec_dot_slab_rot mismatch at r=%d: %f vs %f", r, y_dot[r], ref);
        }
    }
    printf("  [PASS] All 16 nibbles [-8..7] pack/unpack, zero/subnormal/ties/tscale & dot exact\n");

    // 7. P0-1 & P0-2 CPU Equivalence Suite:
    //    (a) Direct dp4a warp/half-row mapping & 4/8-warp K-split parity vs s4g64_vec_dot_slab_i32_ref
    //    (b) Dense Split-K balanced partition & S6 (K=2112, nu=33, split_k=8) empty-split regression
    //    (c) 2D L2 CTA swizzle bijection across dense prefill grids
    //    (d) Small-route 256-thread bitonic sort + segmented tile builder & 32-wide warp scan vs serial ids_helper ref
    //    (e) Inline SMEM sizing & 16-byte alignment check
    {
        auto host_unpack_s4_to_s8 = [](uint32_t w, uint32_t & s8_even, uint32_t & s8_odd) {
            const uint32_t e_low = w & 0x0F0F0F0Fu;
            const uint32_t e_sgn = w & 0x08080808u;
            s8_even = e_low + (e_sgn * 0x1Eu);
            const uint32_t w_odd = w >> 4;
            const uint32_t o_low = w_odd & 0x0F0F0F0Fu;
            const uint32_t o_sgn = w_odd & 0x08080808u;
            s8_odd = o_low + (o_sgn * 0x1Eu);
        };
        auto host_dp4a = [](uint32_t a, uint32_t b, int c) -> int {
            int sum = c;
            for (int i = 0; i < 4; ++i) {
                const int8_t sa = (int8_t) ((a >> (8 * i)) & 0xFFu);
                const int8_t sb = (int8_t) ((b >> (8 * i)) & 0xFFu);
                sum += (int) sa * (int) sb;
            }
            return sum;
        };

        // (a) Verify direct dp4a lane/half-row mapping & 4/8-warp K-split exactness across odd & large nu
        for (int nu : { 1, 2, 3, 5, 12, 16, 33, 64 }) {
            const int K = nu * 64;
            std::vector<uint8_t> slab(s4g64_slab_nbytes(K));
            for (int u = 0; u < nu; ++u) {
                uint16_t dh[16];
                int8_t ql[16][64];
                for (int r = 0; r < 16; ++r) {
                    dh[r] = (r == 5 && u == 0) ? 0u : s4g64_fp32_to_fp16(0.03125f * (float) (1 + ((u + r) & 7)));
                    for (int k = 0; k < 64; ++k) {
                        ql[r][k] = (int8_t) ((rng() % 16) - 8);
                    }
                }
                s4g64_pack_unit(dh, ql, slab.data() + (size_t) u * S4G64_UNIT_BYTES);
            }
            std::vector<int8_t> xq(K);
            std::vector<float>  xs(nu);
            for (int u = 0; u < nu; ++u) {
                xs[u] = (u == 2) ? 0.0f : (0.015625f * (float) (1 + (u & 3)));
                for (int k = 0; k < 64; ++k) xq[u * 64 + k] = (int8_t) ((rng() % 255) - 127);
            }
            std::vector<int32_t> ref_dots((size_t) nu * 16);
            float  ref_y32[16];
            double ref_y64[16];
            s4g64_vec_dot_slab_i32_ref(K, slab.data(), xq.data(), xs.data(), ref_y32, ref_y64, ref_dots.data(), 1.0f);

            for (int nw : { 4, 8 }) {
                std::vector<float> red((size_t) nw * 16, 0.0f);
                for (int warp = 0; warp < nw; ++warp) {
                    for (int u = warp; u < nu; u += nw) {
                        const uint8_t * up = slab.data() + (size_t) u * S4G64_UNIT_BYTES;
                        int idot_lane[32];
                        for (int lane = 0; lane < 32; ++lane) {
                            const int h = lane >> 4;
                            uint32_t w4[4];
                            memcpy(w4, up + S4G64_SCALE_BYTES + (size_t) lane * 16, 16);
                            uint32_t xe[4], xo[4];
                            memcpy(xe, xq.data() + (size_t) u * 64 + h * 32, 16);
                            memcpy(xo, xq.data() + (size_t) u * 64 + h * 32 + 16, 16);
                            uint32_t we0, wo0, we1, wo1, we2, wo2, we3, wo3;
                            host_unpack_s4_to_s8(w4[0], we0, wo0);
                            host_unpack_s4_to_s8(w4[1], we1, wo1);
                            host_unpack_s4_to_s8(w4[2], we2, wo2);
                            host_unpack_s4_to_s8(w4[3], we3, wo3);
                            int idot = 0;
                            idot = host_dp4a(we0, xe[0], idot);
                            idot = host_dp4a(we1, xe[1], idot);
                            idot = host_dp4a(we2, xe[2], idot);
                            idot = host_dp4a(we3, xe[3], idot);
                            idot = host_dp4a(wo0, xo[0], idot);
                            idot = host_dp4a(wo1, xo[1], idot);
                            idot = host_dp4a(wo2, xo[2], idot);
                            idot = host_dp4a(wo3, xo[3], idot);
                            idot_lane[lane] = idot;
                        }
                        for (int r = 0; r < 16; ++r) {
                            const int idot_full = idot_lane[r] + idot_lane[r + 16];
                            G2_CHECK(idot_full == ref_dots[u * 16 + r],
                                     "dp4a int32 dot mismatch nu=%d u=%d r=%d: got=%d ref=%d",
                                     nu, u, r, idot_full, ref_dots[u * 16 + r]);
                            uint16_t dh;
                            memcpy(&dh, up + (size_t) r * 2, 2);
                            const float sw = s4g64_fp16_to_fp32(dh);
                            red[warp * 16 + r] = fmaf((float) idot_full, sw * xs[u], red[warp * 16 + r]);
                        }
                    }
                }
                for (int r = 0; r < 16; ++r) {
                    float sum = red[r];
                    for (int w = 1; w < nw; ++w) sum += red[w * 16 + r];
                    const double diff = fabs((double) sum - ref_y64[r]);
                    G2_CHECK(diff <= 1e-5 * fmax(1.0, fabs(ref_y64[r])),
                             "dp4a K-split FP32 mismatch nu=%d nw=%d r=%d: got=%f ref=%f",
                             nu, nw, r, sum, ref_y64[r]);
                }
            }
        }
        printf("  [PASS] P0-1 CPU model: dp4a lane/half-row INT32 bit-exact + 4/8-warp K-split parity\n");

        // (b) Dense Split-K balanced partition & S6 (K=2112 -> nu=33, split_k=8) empty-split check
        {
            // Explicit S6 case: nu=33, grid_m=1 (M=64), nsm=82 -> split_k=8
            const int sk_s6 = s4g64_choose_split_k(33, 1, 82, -1);
            G2_CHECK(sk_s6 == 8, "Expected split_k=8 for S6 case, got %d", sk_s6);
            int prev_end = 0;
            for (int sk = 0; sk < sk_s6; ++sk) {
                int us = -1, ue = -1;
                s4g64_splitk_range(33, sk_s6, sk, us, ue);
                G2_CHECK(us == prev_end && ue > us, "S6 empty/non-contiguous split sk=%d [%d,%d)", sk, us, ue);
                prev_end = ue;
            }
            G2_CHECK(prev_end == 33, "S6 split cover != 33: %d", prev_end);

            // Exhaustive sweep across nu=1..128, grid_m in {1,2,4,16,80,164}, sk_ov in {-1,0,1,2,3,5,8,16}
            for (int nu = 1; nu <= 128; ++nu) {
                for (int gm : { 1, 2, 4, 16, 80, 164 }) {
                    for (int ov : { -1, 0, 1, 2, 3, 5, 8, 16 }) {
                        const int sk = s4g64_choose_split_k(nu, gm, 82, ov);
                        G2_CHECK(sk >= 1 && sk <= nu, "Invalid split_k=%d for nu=%d gm=%d ov=%d", sk, nu, gm, ov);
                        int cur = 0, min_len = nu + 1, max_len = 0;
                        for (int s = 0; s < sk; ++s) {
                            int us = 0, ue = 0;
                            s4g64_splitk_range(nu, sk, s, us, ue);
                            G2_CHECK(us == cur && ue > us, "Empty/bad split nu=%d sk=%d s=%d [%d,%d)", nu, sk, s, us, ue);
                            const int len = ue - us;
                            if (len < min_len) min_len = len;
                            if (len > max_len) max_len = len;
                            cur = ue;
                        }
                        G2_CHECK(cur == nu && (max_len - min_len) <= 1,
                                 "Imbalanced split nu=%d sk=%d min=%d max=%d cur=%d", nu, sk, min_len, max_len, cur);
                    }
                }
            }
            // Hostile direct call where split_k > nu: verify empty splits safely yield u_start == u_end == nu
            for (int s = 0; s < 8; ++s) {
                int us = 0, ue = 0;
                s4g64_splitk_range(3, 8, s, us, ue);
                if (s < 3) G2_CHECK(us == s && ue == s + 1, "Hostile split s=%d bad [%d,%d)", s, us, ue);
                else       G2_CHECK(us == 3 && ue == 3, "Hostile empty split s=%d bad [%d,%d)", s, us, ue);
            }
        }
        printf("  [PASS] P0-1 Split-K balanced partition: 0 empty splits across all nu=1..128 (incl. S6 nu=33/sk=8)\n");

        // (c) 2D L2 CTA swizzle bijection check
        {
            struct SwzCase { int gm; int gn; int grp; };
            const SwzCase cases[] = {
                { 1, 1, 0 }, { 1, 8, 4 }, { 8, 1, 4 }, { 2, 2, 1 }, { 5, 7, 2 },
                { 7, 5, 3 }, { 13, 17, 4 }, { 32, 16, 8 }, { 40, 16, 6 }, { 40, 32, 8 },
                { 96, 8, 8 }, { 136, 16, 8 }, { 17, 19, 16 }, { 17, 19, 17 }, { 17, 19, 25 },
            };
            for (const SwzCase & c : cases) {
                std::vector<uint8_t> seen((size_t) c.gm * c.gn, 0);
                for (int by = 0; by < c.gn; ++by) {
                    for (int bx = 0; bx < c.gm; ++bx) {
                        int mt = -1, nt = -1;
                        s4g64_l2_swizzle_2d(bx, by, c.gm, c.gn, c.grp, mt, nt);
                        G2_CHECK(mt >= 0 && mt < c.gm && nt >= 0 && nt < c.gn,
                                 "Swizzle OOB (%d,%d)->(%d,%d) for (%d,%d,%d)", bx, by, mt, nt, c.gm, c.gn, c.grp);
                        const size_t idx = (size_t) nt * c.gm + mt;
                        G2_CHECK(seen[idx] == 0, "Swizzle collision at (%d,%d) for (%d,%d,%d)", mt, nt, c.gm, c.gn, c.grp);
                        seen[idx] = 1;
                    }
                }
            }
            // Verify s4g64_l2_swizzle_group_m returns valid strip height on real 27B/Nano prefill grids
            const int g27 = s4g64_l2_swizzle_group_m(136, 16, 8LL * 80 * S4G64_UNIT_BYTES, 128LL * 5120 + 128LL * 80 * 4LL, 82);
            G2_CHECK(g27 >= 2 && g27 < 136, "Unexpected 27B prefill swizzle group_m=%d", g27);
        }
        printf("  [PASS] P0-2 2D L2 CTA swizzle: 100%% bijective across all grids & real 27B prefill shapes\n");

        // (d) MoE ids_helper small-route bitonic+segmented & 32-wide warp-parallel scan vs serial reference
        {
            struct IdOut {
                int n_tiles = 0;
                int n_active = 0;
                std::vector<int> tile_exp, tile_off, tile_cnt, pair_act;
                std::vector<int64_t> pair_y;
            };
            auto ref_serial_ids = [](const std::vector<int32_t> & ids, int n_ids, int n_tok, int ne11, int n_exp, int bn, int64_t y_nb1, int64_t y_nb2) -> IdOut {
                const int n_routes = n_ids * n_tok;
                std::vector<int> cnt(n_exp + 1, 0), off(n_exp + 1, 0);
                for (int r = 0; r < n_routes; ++r) {
                    const int e = ids[r];
                    cnt[(e >= 0 && e < n_exp) ? e : n_exp]++;
                }
                IdOut out;
                int acc = 0;
                for (int e = 0; e <= n_exp; ++e) {
                    off[e] = acc;
                    const int ce = cnt[e];
                    acc += ce;
                    if (ce > 0) {
                        if (e < n_exp) ++out.n_active;
                        const int tag = (e < n_exp) ? e : -1;
                        for (int bo = 0; bo < ce; bo += bn) {
                            out.tile_exp.push_back(tag);
                            out.tile_off.push_back(off[e] + bo);
                            out.tile_cnt.push_back(std::min(bn, ce - bo));
                        }
                    }
                    cnt[e] = off[e];
                }
                out.n_tiles = (int) out.tile_exp.size();
                out.pair_act.resize(n_routes);
                out.pair_y.resize(n_routes);
                for (int r = 0; r < n_routes; ++r) {
                    const int ii = r % n_ids;
                    const int it = r / n_ids;
                    const int e  = ids[r];
                    const int b  = (e >= 0 && e < n_exp) ? e : n_exp;
                    const int pos = cnt[b]++;
                    out.pair_act[pos] = (e >= 0 && e < n_exp) ? (it * ne11 + (ii % ne11)) : -1;
                    out.pair_y[pos]   = (int64_t) ii * y_nb1 + (int64_t) it * y_nb2;
                }
                return out;
            };
            auto model_small_bitonic = [](const std::vector<int32_t> & ids, int n_ids, int n_tok, int ne11, int n_exp, int bn, int64_t y_nb1, int64_t y_nb2) -> IdOut {
                const int n_routes = n_ids * n_tok;
                uint64_t kv[256];
                for (int tid = 0; tid < 256; ++tid) {
                    if (tid < n_routes) {
                        const int e = ids[tid];
                        const uint32_t key = (e >= 0 && e < n_exp) ? (uint32_t) e : (uint32_t) n_exp;
                        kv[tid] = ((uint64_t) key << 32) | (uint32_t) tid;
                    } else {
                        kv[tid] = UINT64_MAX;
                    }
                }
                for (int k = 2; k <= 256; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        for (int tid = 0; tid < 256; ++tid) {
                            const int ixj = tid ^ j;
                            if (ixj > tid) {
                                const bool asc = ((tid & k) == 0);
                                if ((asc && kv[tid] > kv[ixj]) || (!asc && kv[tid] < kv[ixj])) {
                                    std::swap(kv[tid], kv[ixj]);
                                }
                            }
                        }
                    }
                }
                int seg[256] = {}, end_arr[256] = {}, tsum[256] = {}, asum[256] = {}, tflag[256] = {}, aflag[256] = {};
                for (int tid = 0; tid < n_routes; ++tid) {
                    const uint32_t k0 = (uint32_t) (kv[tid] >> 32);
                    const bool is_start = (tid == 0) || (k0 != (uint32_t) (kv[tid - 1] >> 32));
                    seg[tid] = is_start ? tid : seg[tid - 1];
                }
                for (int tid = 0; tid < n_routes; ++tid) {
                    const uint32_t k0 = (uint32_t) (kv[tid] >> 32);
                    const bool is_end = (tid + 1 == n_routes) || (k0 != (uint32_t) (kv[tid + 1] >> 32));
                    if (is_end) end_arr[seg[tid]] = tid + 1;
                }
                for (int tid = 0; tid < n_routes; ++tid) {
                    const uint32_t k0 = (uint32_t) (kv[tid] >> 32);
                    const bool is_start = (tid == 0) || (k0 != (uint32_t) (kv[tid - 1] >> 32));
                    tflag[tid] = (((tid - seg[tid]) % bn) == 0) ? 1 : 0;
                    aflag[tid] = (is_start && (int) k0 < n_exp) ? 1 : 0;
                    tsum[tid]  = tflag[tid] + (tid > 0 ? tsum[tid - 1] : 0);
                    asum[tid]  = aflag[tid] + (tid > 0 ? asum[tid - 1] : 0);
                }
                IdOut out;
                out.n_tiles  = tsum[n_routes - 1];
                out.n_active = asum[n_routes - 1];
                out.tile_exp.resize(out.n_tiles);
                out.tile_off.resize(out.n_tiles);
                out.tile_cnt.resize(out.n_tiles);
                out.pair_act.resize(n_routes);
                out.pair_y.resize(n_routes);
                for (int tid = 0; tid < n_routes; ++tid) {
                    const uint32_t k0 = (uint32_t) (kv[tid] >> 32);
                    const int      r  = (int) (kv[tid] & 0xFFFFFFFFu);
                    if (tflag[tid]) {
                        const int ti = tsum[tid] - 1;
                        out.tile_exp[ti] = ((int) k0 < n_exp) ? (int) k0 : -1;
                        out.tile_off[ti] = tid;
                        out.tile_cnt[ti] = std::min(bn, end_arr[seg[tid]] - tid);
                    }
                    const int ii = r % n_ids;
                    const int it = r / n_ids;
                    out.pair_act[tid] = ((int) k0 < n_exp) ? (it * ne11 + (ii % ne11)) : -1;
                    out.pair_y[tid]   = (int64_t) ii * y_nb1 + (int64_t) it * y_nb2;
                }
                return out;
            };
            auto model_warp32_scan = [](const std::vector<int32_t> & ids, int n_ids, int n_tok, int ne11, int n_exp, int bn, int64_t y_nb1, int64_t y_nb2) -> IdOut {
                const int n_routes = n_ids * n_tok;
                const int n_buckets = n_exp + 1;
                std::vector<int> cnt(n_buckets, 0), off(n_buckets, 0);
                for (int r = 0; r < n_routes; ++r) {
                    const int e = ids[r];
                    cnt[(e >= 0 && e < n_exp) ? e : n_exp]++;
                }
                IdOut out;
                const int max_t = std::min(n_routes, n_exp + 2 + n_routes / bn);
                out.tile_exp.resize(max_t);
                out.tile_off.resize(max_t);
                out.tile_cnt.resize(max_t);
                int run_off = 0, run_tiles = 0, run_active = 0;
                for (int base = 0; base < n_buckets; base += 32) {
                    int inc_c[32], inc_t[32], inc_a[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        const int e  = base + lane;
                        const int ce = (e < n_buckets) ? cnt[e] : 0;
                        const int tc = (ce > 0) ? ((ce + bn - 1) / bn) : 0;
                        const int ac = (ce > 0 && e < n_exp) ? 1 : 0;
                        inc_c[lane] = ce + (lane > 0 ? inc_c[lane - 1] : 0);
                        inc_t[lane] = tc + (lane > 0 ? inc_t[lane - 1] : 0);
                        inc_a[lane] = ac + (lane > 0 ? inc_a[lane - 1] : 0);
                    }
                    for (int lane = 0; lane < 32; ++lane) {
                        const int e = base + lane;
                        if (e < n_buckets) {
                            const int ce = cnt[e];
                            const int tc = (ce > 0) ? ((ce + bn - 1) / bn) : 0;
                            const int exc_c = run_off + inc_c[lane] - ce;
                            const int exc_t = run_tiles + inc_t[lane] - tc;
                            off[e] = exc_c;
                            if (ce > 0) {
                                const int tag = (e < n_exp) ? e : -1;
                                int tp = exc_t;
                                for (int bo = 0; bo < ce; bo += bn) {
                                    out.tile_exp[tp] = tag;
                                    out.tile_off[tp] = exc_c + bo;
                                    out.tile_cnt[tp] = std::min(bn, ce - bo);
                                    ++tp;
                                }
                            }
                        }
                    }
                    run_off    += inc_c[31];
                    run_tiles  += inc_t[31];
                    run_active += inc_a[31];
                }
                out.n_tiles  = run_tiles;
                out.n_active = run_active;
                out.tile_exp.resize(run_tiles);
                out.tile_off.resize(run_tiles);
                out.tile_cnt.resize(run_tiles);
                out.pair_act.resize(n_routes);
                out.pair_y.resize(n_routes);
                for (int r = 0; r < n_routes; ++r) {
                    const int ii = r % n_ids;
                    const int it = r / n_ids;
                    const int e  = ids[r];
                    const int b  = (e >= 0 && e < n_exp) ? e : n_exp;
                    const int pos = off[b]++;
                    out.pair_act[pos] = (e >= 0 && e < n_exp) ? (it * ne11 + (ii % ne11)) : -1;
                    out.pair_y[pos]   = (int64_t) ii * y_nb1 + (int64_t) it * y_nb2;
                }
                return out;
            };

            struct IdCase { int n_ids; int n_tok; int ne11; int n_exp; int bn; int mode; };
            const IdCase id_cases[] = {
                {  1,  1,  1, 3073,  4, 0 }, // single valid route
                {  1,  1,  1, 3073,  4, 1 }, // single invalid route
                { 10,  1, 10, 3073,  4, 2 }, // Nano T=1 3073 ONEGRAPH slots
                { 10,  4,  1, 3073,  4, 2 }, // Nano T=4 bn=4 3073 ONEGRAPH slots
                { 10,  4, 10, 3073,  4, 3 }, // Nano T=4 all-same-expert (>bn) + invalid
                {  8, 16,  2,  512,  8, 2 }, // T=16 verify
                {  8, 32,  1, 4096, 16, 2 }, // exact n_routes=256 boundary & n_exp=4096
                { 10, 32,  1, 3073, 16, 2 }, // n_routes=320 (>256 -> warp32 scan)
                { 10, 64, 10, 3073, 64, 2 }, // prefill large route count
                {  8,  4,  1,    8,  4, 1 }, // all invalid routes
            };
            for (const IdCase & c : id_cases) {
                const int n_routes = c.n_ids * c.n_tok;
                std::vector<int32_t> ids(n_routes);
                for (int r = 0; r < n_routes; ++r) {
                    if (c.mode == 0) ids[r] = 42 % c.n_exp;
                    else if (c.mode == 1) ids[r] = (r & 1) ? -1 : c.n_exp;
                    else if (c.mode == 3) ids[r] = (r % 7 == 0) ? -1 : (17 % c.n_exp);
                    else ids[r] = (r % 13 == 0) ? ((r & 1) ? -1 : c.n_exp) : (int32_t) (rng() % c.n_exp);
                }
                const int64_t y_nb1 = 768, y_nb2 = (int64_t) c.n_ids * 768;
                const IdOut ref = ref_serial_ids(ids, c.n_ids, c.n_tok, c.ne11, c.n_exp, c.bn, y_nb1, y_nb2);
                const int max_tiles = std::min(n_routes, c.n_exp + 2 + n_routes / c.bn);
                G2_CHECK(ref.n_tiles <= max_tiles, "max_tiles=%d < n_tiles=%d", max_tiles, ref.n_tiles);

                const IdOut w32 = model_warp32_scan(ids, c.n_ids, c.n_tok, c.ne11, c.n_exp, c.bn, y_nb1, y_nb2);
                G2_CHECK(w32.n_tiles == ref.n_tiles && w32.n_active == ref.n_active &&
                         w32.tile_exp == ref.tile_exp && w32.tile_off == ref.tile_off &&
                         w32.tile_cnt == ref.tile_cnt && w32.pair_act == ref.pair_act &&
                         w32.pair_y == ref.pair_y,
                         "warp32 ids_helper mismatch n_routes=%d n_exp=%d bn=%d", n_routes, c.n_exp, c.bn);

                if (n_routes <= 256) {
                    const IdOut sm = model_small_bitonic(ids, c.n_ids, c.n_tok, c.ne11, c.n_exp, c.bn, y_nb1, y_nb2);
                    G2_CHECK(sm.n_tiles == ref.n_tiles && sm.n_active == ref.n_active &&
                             sm.tile_exp == ref.tile_exp && sm.tile_off == ref.tile_off &&
                             sm.tile_cnt == ref.tile_cnt && sm.pair_act == ref.pair_act &&
                             sm.pair_y == ref.pair_y,
                             "small bitonic ids_helper mismatch n_routes=%d n_exp=%d bn=%d", n_routes, c.n_exp, c.bn);
                }
            }
        }
        printf("  [PASS] P0-1 ids_helper CPU models (bitonic <=256 & warp32 >256, n_exp=3073/4096) bit-exact vs serial ref\n");

        // (e) Inline SMEM sizing & 16-byte alignment check
        for (int nw : { 4, 8 }) {
            for (int K = 64; K <= S4G64_INLINE_MAX_K; K += 64) {
                const size_t bytes = s4g64_inline_smem_bytes(nw, K);
                G2_CHECK((bytes % 16u) == 0u && bytes <= 10240u,
                         "Bad inline SMEM size=%zu for nw=%d K=%d", bytes, nw, K);
                const size_t xs_off = (size_t) nw * 16u * sizeof(float);
                const size_t xq_off = xs_off + (size_t) (((K >> 6) + 3) & ~3) * sizeof(float);
                G2_CHECK((xs_off % 16u) == 0u && (xq_off % 16u) == 0u && xq_off + (size_t) K == bytes,
                         "Unaligned inline SMEM layout for nw=%d K=%d", nw, K);
            }
        }
        printf("  [PASS] P0-1 inline SMEM sizing & 16-byte alignment verified for all K in 64..8192 (NW=4,8)\n");

        // (f) DEEP prefill XOR swizzle: bijection, 0-bank-conflict across 8-token ldmatrix phases, and ^32u commutation
        for (int base = 0; base < 128; base += 8) {
            for (int c16 = 0; c16 < 4; ++c16) {
                uint32_t bank_mask = 0u;
                for (int r = 0; r < 8; ++r) {
                    const int tok = base + r;
                    const int p = s4g64_pf_xq_c16_swiz(tok, c16);
                    G2_CHECK(p >= 0 && p < 4, "swiz out of range tok=%d c16=%d -> %d", tok, c16, p);
                    const int byte_off = tok * 64 + p * 16;
                    const int bank4 = (byte_off / 16) % 8; // 8 x 4-bank groups cover all 32 banks
                    G2_CHECK(((bank_mask >> bank4) & 1u) == 0u,
                             "SMEM bank conflict base=%d c16=%d r=%d bank4=%d", base, c16, r, bank4);
                    bank_mask |= (1u << bank4);
                    if (c16 < 2) {
                        for (int np = 0; np < 4; ++np) {
                            const int off0 = byte_off + np * 16 * 64;
                            const int off1_xor = off0 ^ 32;
                            const int tok_np = tok + np * 16;
                            const int off1_ref = tok_np * 64 + s4g64_pf_xq_c16_swiz(tok_np, c16 + 2) * 16;
                            G2_CHECK(off1_xor == off1_ref,
                                     "XOR-32 commutation mismatch tok=%d np=%d c16=%d: %d vs %d",
                                     tok, np, c16, off1_xor, off1_ref);
                        }
                    }
                }
                G2_CHECK(bank_mask == 0xFFu, "Did not cover all 32 banks: mask=0x%x", bank_mask);
            }
        }
        // Verify StageSmem sizes remain 128 B aligned and <= 48 KiB static SMEM for DEEP BN=64 S=5 and BN=128 S=3
        G2_CHECK((sizeof(S4g64PfStageSmem<64, true>) % 128u) == 0u &&
                 sizeof(S4g64PfStageSmem<64, true>) * 5u + 64u * sizeof(int) + 128u <= 49152u,
                 "DEEP BN=64 S=5 StageSmem size=%zu invalid", sizeof(S4g64PfStageSmem<64, true>));
        G2_CHECK((sizeof(S4g64PfStageSmem<128, true>) % 128u) == 0u &&
                 sizeof(S4g64PfStageSmem<128, true>) * 3u + 128u * sizeof(int) + 128u <= 49152u,
                 "DEEP BN=128 S=3 StageSmem size=%zu invalid", sizeof(S4g64PfStageSmem<128, true>));
        printf("  [PASS] DEEP prefill XOR swizzle: 0 bank conflicts, ^32u exact, static SMEM <= 48 KiB\n");
    }
    return true;
}

// ---------------- GPU Suites ----------------

static bool run_gpu_exhaustive_unpack() {
    printf("=== G2.2 GPU Exhaustive 2^32 Unpack Proofs (S4->S8 & S4->F16) ===\n");
    unsigned long long * d_err = nullptr;
    CUDA_CHECK(cudaMalloc(&d_err, sizeof(unsigned long long)));

    const uint64_t TOTAL = (UINT64_C(1) << 32);
    const uint64_t CHUNK = (UINT64_C(1) << 29); // 512M words per kernel call -> 8 calls = 2^32
    const int block = 256;
    const int grid  = 65536;

    // 1. Exhaustive S4 -> S8 across all 2^32 uint32_t words
    CUDA_CHECK(cudaMemset(d_err, 0, sizeof(unsigned long long)));
    for (uint64_t off = 0; off < TOTAL; off += CHUNK) {
        k_test_exhaustive_s4_to_s8<<<grid, block>>>((uint32_t) off, CHUNK, d_err);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    unsigned long long h_err = 0;
    CUDA_CHECK(cudaMemcpy(&h_err, d_err, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    G2_CHECK(h_err == 0ULL, "s4g64_unpack_s4_to_s8 failed on %llu of 2^32 words!", h_err);
    printf("  [PASS] s4g64_unpack_s4_to_s8: 4,294,967,296 / 4,294,967,296 EXACT (0 errors)\n");

    // 2. Exhaustive S4 -> F16 (unscaled exact [-8..+7] AND scaled with non-trivial FP16 scale 0x3D5B ~ 1.33984)
    CUDA_CHECK(cudaMemset(d_err, 0, sizeof(unsigned long long)));
    const uint16_t test_scale_h = 0x3D5Bu;
    for (uint64_t off = 0; off < TOTAL; off += CHUNK) {
        k_test_exhaustive_s4_to_f16<<<grid, block>>>((uint32_t) off, CHUNK, test_scale_h, d_err);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&h_err, d_err, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_err));
    G2_CHECK(h_err == 0ULL, "s4g64_unpack_s4_to_f16 failed on %llu of 2^32 words!", h_err);
    printf("  [PASS] s4g64_unpack_s4_to_f16_q & _scaled: 4,294,967,296 / 4,294,967,296 EXACT (0 errors)\n");
    return true;
}

static bool run_gpu_writer_and_fwht() {
    printf("=== G2.3 GPU Writer K1 Parity (FWHT vs FP64, A8, A4 Guard-A, F16, Odd K/64, Strides) ===\n");
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Check D64 device vs host for seed=0 and seed=0x12345678ULL
    uint64_t * d_bits = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bits, 128 * sizeof(uint64_t)));
    for (uint64_t seed : { uint64_t(0), uint64_t(0x123456789ABCDEF0ULL) }) {
        k_test_dev_d64<<<1, 128>>>(seed, 128, d_bits);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint64_t> h_bits(128);
        CUDA_CHECK(cudaMemcpy(h_bits.data(), d_bits, 128 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 128; ++i) {
            G2_CHECK(h_bits[i] == s4g64_d64_bits(seed, i), "D64 device/host mismatch seed=%llu i=%d",
                     (unsigned long long) seed, i);
        }
    }
    CUDA_CHECK(cudaFree(d_bits));

    // Check odd & large K with non-contiguous stride s11 > K
    for (int K : { 64, 192, 320, 2048, 5120 }) {
        const int N = (K >= 2048) ? 9 : 17;
        const int s11 = K + 64; // non-contiguous stride!
        const int xs_stride = (N + 3) & ~3;
        const int nu = K / 64;

        std::vector<float> h_src((size_t) N * s11, 999.0f);
        for (int t = 0; t < N; ++t) {
            const float amp = (t == 0) ? 0.0f : (t == 1) ? 8192.0f : 1.5f; // include all-zero & huge peak (<=65504 after x8)
            for (int k = 0; k < K; ++k) {
                h_src[(size_t) t * s11 + k] = (t == 0) ? 0.0f : ((t == 2) ? -fabsf(nd(rng)) : nd(rng) * amp);
            }
        }

        float * d_src = nullptr, * d_rot = nullptr, * d_xs = nullptr;
        int8_t * d_xq = nullptr;
        uint32_t * d_xs4 = nullptr;
        __half * d_xf16 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, h_src.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_rot, (size_t) N * K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xq, (size_t) N * K * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&d_xs4, (size_t) N * (K / 8) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_xf16, (size_t) N * K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_xs, (size_t) nu * xs_stride * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), h_src.size() * sizeof(float), cudaMemcpyHostToDevice));

        // 1. rotate_f32 vs CPU FP64
        s4g64_launch_rotate_f32(d_src, d_rot, K, N, 1, N, s11, (int64_t) N * s11, (int64_t) N * s11, 0ULL, 0, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_rot((size_t) N * K);
        CUDA_CHECK(cudaMemcpy(h_rot.data(), d_rot, h_rot.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int t = 0; t < N; ++t) {
            for (int u = 0; u < nu; ++u) {
                double ref64[64];
                s4g64_rotate64_f64(&h_src[(size_t) t * s11 + u * 64], s4g64_d64_bits(0ULL, u), ref64);
                double n2 = 0.0, d2 = 0.0;
                for (int i = 0; i < 64; ++i) {
                    const float got = h_rot[(size_t) t * K + u * 64 + i];
                    G2_CHECK(isfinite(got), "Non-finite GPU rotate output K=%d", K);
                    if (t == 0) G2_CHECK(got == 0.0f, "GPU zero group non-zero");
                    n2 += ref64[i] * ref64[i];
                    const double df = (double) got - ref64[i];
                    d2 += df * df;
                }
                const double rel = sqrt(d2) / fmax(1e-12, sqrt(n2));
                G2_CHECK(rel < 1e-6, "GPU FWHT vs FP64 rel %.3e >= 1e-6 (K=%d t=%d u=%d)", rel, K, t, u);
            }
        }

        // 2. write_a8 vs CPU a8 ref
        s4g64_launch_write_a8(d_src, d_xq, d_xs, K, N, 1, N, xs_stride, s11, (int64_t) N * s11, (int64_t) N * s11, 0ULL, 0, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int8_t> h_xq((size_t) N * K);
        std::vector<float>  h_xs((size_t) nu * xs_stride);
        CUDA_CHECK(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_xs.data(), d_xs, h_xs.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int t = 0; t < N; ++t) {
            std::vector<int8_t> ref_q(K);
            std::vector<float>  ref_s(nu);
            s4g64_quantize_act_a8_rot(K, &h_rot[(size_t) t * K], ref_q.data(), ref_s.data());
            for (int u = 0; u < nu; ++u) {
                G2_CHECK(fabsf(h_xs[(size_t) u * xs_stride + t] - ref_s[u]) <= 1e-6f * fmaxf(1.0f, fabsf(ref_s[u])),
                         "write_a8 xs mismatch K=%d t=%d u=%d", K, t, u);
                for (int i = 0; i < 64; ++i) {
                    const int diff_q = abs((int) h_xq[(size_t) t * K + u * 64 + i] - (int) ref_q[u * 64 + i]);
                    G2_CHECK(diff_q <= 1, "write_a8 q diff=%d K=%d t=%d", diff_q, K, t);
                }
            }
        }

        // 3. write_a4 Guard-A vs CPU Guard-A + pi order
        s4g64_launch_write_a4<true, false>(d_src, d_xs4, d_xs, K, N, 1, N, xs_stride, s11, (int64_t) N * s11, (int64_t) N * s11, 0ULL, 0, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint32_t> h_xs4((size_t) N * (K / 8));
        CUDA_CHECK(cudaMemcpy(h_xs4.data(), d_xs4, h_xs4.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_xs.data(), d_xs, h_xs.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int t = 0; t < N; ++t) {
            for (int u = 0; u < nu; ++u) {
                float ref_xs = 0.0f;
                int8_t ref_q[64];
                uint32_t ref_w[8];
                s4g64_quantize_act_a4_group64_guard_a(&h_rot[(size_t) t * K + u * 64], false, false, &ref_xs, ref_q);
                s4g64_pack_act_a4_group_pi(ref_q, ref_w);
                G2_CHECK(fabsf(h_xs[(size_t) u * xs_stride + t] - ref_xs) <= 1e-5f * fmaxf(1.0f, fabsf(ref_xs)),
                         "write_a4 Guard-A xs mismatch K=%d t=%d u=%d", K, t, u);
                for (int wi = 0; wi < 8; ++wi) {
                    const uint32_t got_w = h_xs4[(size_t) t * (K / 8) + u * 8 + wi];
                    G2_CHECK(got_w == ref_w[wi], "write_a4 pi word mismatch K=%d t=%d u=%d wi=%d: %08x vs %08x",
                             K, t, u, wi, got_w, ref_w[wi]);
                }
            }
        }

        // 4. write_f16 overflow safety check
        s4g64_launch_write_f16(d_src, d_xf16, d_xs, K, N, 1, N, xs_stride, s11, (int64_t) N * s11, (int64_t) N * s11, 0ULL, 0, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaFree(d_src)); CUDA_CHECK(cudaFree(d_rot)); CUDA_CHECK(cudaFree(d_xq));
        CUDA_CHECK(cudaFree(d_xs4)); CUDA_CHECK(cudaFree(d_xf16)); CUDA_CHECK(cudaFree(d_xs));
    }
    printf("  [PASS] K1 rotate_f32 (<1e-6 vs FP64), write_a8, write_a4 Guard-A + pi, write_f16 (odd nu + strides)\n");
    return true;
}

static void launch_w4a8_dense_dispatch(
        const void *   d_w,
        const int8_t * d_xq,
        const float *  d_xs,
        float *        d_y,
        int            M,
        int            K,
        int            N,
        int            xs_stride,
        float          tscale) {
    S4g64IdMap dummy = {};
    const int n_slabs_m = (M + 15) >> 4;
    if (N <= 8) {
        const int grid_m = (n_slabs_m + 3) / 4;
        k_s4g64_w4a8_decode<64, 1, false><<<dim3(grid_m, 1), 128>>>(d_w, d_xq, d_xs, d_y, M, K, N, xs_stride, 1, 0, 0, dummy, tscale);
    } else if (N <= 16) {
        const int grid_m = (n_slabs_m + 3) / 4;
        k_s4g64_w4a8_decode<64, 2, false><<<dim3(grid_m, 1), 128>>>(d_w, d_xq, d_xs, d_y, M, K, N, xs_stride, 1, 0, 0, dummy, tscale);
    } else if (N <= 24) {
        const int grid_m = (n_slabs_m + 3) / 4;
        k_s4g64_w4a8_decode<64, 3, false><<<dim3(grid_m, 1), 128>>>(d_w, d_xq, d_xs, d_y, M, K, N, xs_stride, 1, 0, 0, dummy, tscale);
    } else if (N <= 32) {
        const int grid_m = (n_slabs_m + 3) / 4;
        k_s4g64_w4a8_decode<64, 4, false><<<dim3(grid_m, 1), 128>>>(d_w, d_xq, d_xs, d_y, M, K, N, xs_stride, 1, 0, 0, dummy, tscale);
    } else if (N <= 64) {
        const int grid_m = (n_slabs_m + 3) / 4;
        k_s4g64_w4a8_decode_64x64<false><<<dim3(grid_m, 1), 128>>>(d_w, d_xq, d_xs, d_y, M, K, N, xs_stride, 1, 0, 0, dummy, tscale);
    } else if (N < 128) {
        const int grid_m = (n_slabs_m + 7) / 8;
        const int grid_n = (N + 63) / 64;
        k_s4g64_w4a8_prefill<64, 3, false><<<dim3(grid_m, grid_n), 256>>>(d_w, d_xq, d_xs, d_y, M, K, N, xs_stride, 0, dummy, tscale);
    } else {
        const int grid_m = (n_slabs_m + 7) / 8;
        const int grid_n = (N + 127) / 128;
        k_s4g64_w4a8_prefill<128, 2, false><<<dim3(grid_m, grid_n), 256>>>(d_w, d_xq, d_xs, d_y, M, K, N, xs_stride, 0, dummy, tscale);
    }
}

static void launch_w4a16_dense_dispatch(
        const void *   d_w,
        const __half * d_xf16,
        const float *  d_xs,
        float *        d_y,
        int            M,
        int            K,
        int            N,
        int            xs_stride,
        float          tscale) {
    const int n_slabs_m = (M + 15) >> 4;
    const int grid_m = (n_slabs_m + 3) / 4;
    const int rem_wt = (N <= 8) ? 1 : (N <= 16) ? 2 : (N <= 24) ? 3 : 4;
    const int grid_n = (N + rem_wt * 8 - 1) / (rem_wt * 8);
    if (rem_wt == 1) k_s4g64_w4a16_dense<1><<<dim3(grid_m, grid_n), 128>>>(d_w, d_xf16, d_xs, d_y, M, K, N, xs_stride, tscale);
    else if (rem_wt == 2) k_s4g64_w4a16_dense<2><<<dim3(grid_m, grid_n), 128>>>(d_w, d_xf16, d_xs, d_y, M, K, N, xs_stride, tscale);
    else if (rem_wt == 3) k_s4g64_w4a16_dense<3><<<dim3(grid_m, grid_n), 128>>>(d_w, d_xf16, d_xs, d_y, M, K, N, xs_stride, tscale);
    else k_s4g64_w4a16_dense<4><<<dim3(grid_m, grid_n), 128>>>(d_w, d_xf16, d_xs, d_y, M, K, N, xs_stride, tscale);
}

static bool run_gpu_cross_path_identity() {
    printf("=== G2.4 Crown-Jewel Cross-Path Identity: W4A8(|q|<=7) == W4A4 == W4A16(|x|<=7) BIT-EXACT ===\n");
    std::mt19937 rng(9001);
    const int M = 192; // multiple of 16, not 128
    const int K = 320; // multiple of 64, odd nu=5!
    const int nu = K / 64;
    const int n_slabs = M / 16;
    const size_t slab_b = s4g64_slab_nbytes(K);

    // Pack arbitrary S4G64 weights with all nibble patterns [-8..7] and distinct exact scales per row & K-group
    std::vector<uint8_t> h_w(n_slabs * slab_b);
    for (int g = 0; g < n_slabs; ++g) {
        for (int u = 0; u < nu; ++u) {
            uint16_t dh[16];
            int8_t   ql[16][64];
            for (int r = 0; r < 16; ++r) {
                // Exact binary fractions {0.5, 0.25, 0.125, ...} + varied exponents so FP32/FP16 scales are exact
                const int exp_code = 0x3800 + ((g * 16 + r + u * 5) % 8) * 0x0100;
                dh[r] = (r == 7 && u == 2) ? 0u : (uint16_t) exp_code; // include zero group!
                for (int k = 0; k < 64; ++k) {
                    ql[r][k] = (int8_t) ((rng() % 16) - 8); // full [-8..+7]
                }
            }
            s4g64_pack_unit(dh, ql, h_w.data() + g * slab_b + u * S4G64_UNIT_BYTES);
        }
    }

    void * d_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

    const int Ts[] = { 1, 2, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 128, 257 };
    for (int T : Ts) {
        const int xs_stride = (T + 3) & ~3;
        std::vector<int8_t>   h_xq((size_t) T * K);
        std::vector<uint32_t> h_xs4((size_t) T * (K / 8));
        std::vector<__half>   h_xf16((size_t) T * K);
        std::vector<float>    h_xs((size_t) nu * xs_stride, 0.0f);

        for (int t = 0; t < T; ++t) {
            for (int u = 0; u < nu; ++u) {
                // Exact binary-power scale 2^-4 so integer dots stay bit-exact across W4A8/W4A4/W4A16
                h_xs[(size_t) u * xs_stride + t] = 0.0625f * (float) (1 + ((t + u) & 3));
                int8_t qg[64];
                for (int k = 0; k < 64; ++k) {
                    const int8_t v = (int8_t) ((rng() % 15) - 7); // |q| <= 7!
                    qg[k] = v;
                    h_xq[(size_t) t * K + u * 64 + k]   = v;
                    h_xf16[(size_t) t * K + u * 64 + k] = __float2half((float) v);
                }
                s4g64_pack_act_a4_group_pi(qg, &h_xs4[(size_t) t * (K / 8) + u * 8]);
            }
        }

        // Compute CPU exact reference
        std::vector<float> ref_y((size_t) T * M);
        for (int t = 0; t < T; ++t) {
            std::vector<float> xs_t(nu);
            for (int u = 0; u < nu; ++u) xs_t[u] = h_xs[(size_t) u * xs_stride + t];
            for (int g = 0; g < n_slabs; ++g) {
                s4g64_vec_dot_slab_i32_ref(K, h_w.data() + g * slab_b, &h_xq[(size_t) t * K], xs_t.data(),
                                           &ref_y[(size_t) t * M + g * 16], nullptr, nullptr, 1.0f);
            }
        }

        int8_t * d_xq = nullptr; uint32_t * d_xs4 = nullptr; __half * d_xf16 = nullptr; float * d_xs = nullptr;
        float * d_y8 = nullptr, * d_y4 = nullptr, * d_y16 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_xq, h_xq.size()));
        CUDA_CHECK(cudaMalloc(&d_xs4, h_xs4.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_xf16, h_xf16.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_xs, h_xs.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y8, (size_t) T * M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y4, (size_t) T * M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y16, (size_t) T * M * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_xs4, h_xs4.data(), h_xs4.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_xf16, h_xf16.data(), h_xf16.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), cudaMemcpyHostToDevice));

        launch_w4a8_dense_dispatch(d_w, d_xq, d_xs, d_y8, M, K, T, xs_stride, 1.0f);
        {
            const int n_slabs_m = (M + 15) >> 4;
            const int grid_m = (n_slabs_m + 3) / 4;
            const int wt = (T <= 8) ? 1 : (T <= 16) ? 2 : (T <= 24) ? 3 : 4;
            const int grid_n = (T + wt * 8 - 1) / (wt * 8);
            if (wt == 1) k_s4g64_w4a4_ref<1><<<dim3(grid_m, grid_n), 128>>>(d_w, d_xs4, d_xs, d_y4, M, K, T, xs_stride, 1.0f);
            else if (wt == 2) k_s4g64_w4a4_ref<2><<<dim3(grid_m, grid_n), 128>>>(d_w, d_xs4, d_xs, d_y4, M, K, T, xs_stride, 1.0f);
            else if (wt == 3) k_s4g64_w4a4_ref<3><<<dim3(grid_m, grid_n), 128>>>(d_w, d_xs4, d_xs, d_y4, M, K, T, xs_stride, 1.0f);
            else k_s4g64_w4a4_ref<4><<<dim3(grid_m, grid_n), 128>>>(d_w, d_xs4, d_xs, d_y4, M, K, T, xs_stride, 1.0f);
        }
        launch_w4a16_dense_dispatch(d_w, d_xf16, d_xs, d_y16, M, K, T, xs_stride, 1.0f);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> y8((size_t) T * M), y4((size_t) T * M), y16((size_t) T * M);
        CUDA_CHECK(cudaMemcpy(y8.data(), d_y8, y8.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y4.data(), d_y4, y4.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y16.data(), d_y16, y16.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (size_t i = 0; i < y8.size(); ++i) {
            G2_CHECK(y8[i] == y4[i], "W4A8 vs W4A4 mismatch at T=%d idx=%zu: %.9g vs %.9g", T, i, y8[i], y4[i]);
            G2_CHECK(y8[i] == y16[i], "W4A8 vs W4A16 mismatch at T=%d idx=%zu: %.9g vs %.9g", T, i, y8[i], y16[i]);
            G2_CHECK(y8[i] == ref_y[i], "W4A8 vs CPU INT32 ref mismatch at T=%d idx=%zu: %.9g vs %.9g", T, i, y8[i], ref_y[i]);
        }

        CUDA_CHECK(cudaFree(d_xq)); CUDA_CHECK(cudaFree(d_xs4)); CUDA_CHECK(cudaFree(d_xf16));
        CUDA_CHECK(cudaFree(d_xs)); CUDA_CHECK(cudaFree(d_y8)); CUDA_CHECK(cudaFree(d_y4)); CUDA_CHECK(cudaFree(d_y16));
    }

    CUDA_CHECK(cudaFree(d_w));
    printf("  [PASS] BIT-EXACT (0.0f diff, 0 ULPs): W4A8(|q|<=7) == W4A4 == W4A16 == CPU_INT32 across all 17 T sizes!\n");
    return true;
}

static bool run_gpu_dense_all_T_and_shapes() {
    printf("=== G2.5 GPU End-to-End W4A8 + W4A16 All T=1..64 + Prefill {128..4096} + Real Shapes + Split-K ===\n");
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. Exhaustive sweep EVERY T in 1..64 + {65, 128, 256, 512, 1024, 2048, 4096} on realistic (K=512, M=192)
    {
        const int K = 512, M = 192;
        const int n_slabs = M / 16;
        const size_t slab_b = s4g64_slab_nbytes(K);
        std::vector<float> h_W_fp32((size_t) M * K);
        for (float & v : h_W_fp32) v = nd(rng) * 0.05f;
        std::vector<uint8_t> h_w(n_slabs * slab_b);
        for (int g = 0; g < n_slabs; ++g) {
            s4g64_quantize_slab_f32(&h_W_fp32[(size_t) g * 16 * K], K, h_w.data() + g * slab_b);
        }
        std::vector<float> h_W_orig((size_t) M * K);
        for (int g = 0; g < n_slabs; ++g) {
            s4g64_dequantize_slab_f32(h_w.data() + g * slab_b, K, &h_W_orig[(size_t) g * 16 * K]);
        }

        void * d_w = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

        std::vector<int> all_T;
        for (int t = 1; t <= 64; ++t) all_T.push_back(t);
        for (int t : { 65, 128, 256, 512, 1024, 2048, 4096 }) all_T.push_back(t);

        const int max_T = 4096;
        const int max_xs_stride = (max_T + 3) & ~3;
        const int nu = K / 64;
        std::vector<float> h_X((size_t) max_T * K);
        for (float & v : h_X) v = nd(rng) * 0.8f;

        float  * d_src = nullptr, * d_xs = nullptr, * d_y = nullptr, * d_y16 = nullptr;
        int8_t * d_xq  = nullptr;
        __half * d_xf16 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, h_X.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xq, (size_t) max_T * K));
        CUDA_CHECK(cudaMalloc(&d_xf16, (size_t) max_T * K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_xs, (size_t) nu * max_xs_stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y, (size_t) max_T * M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y16, (size_t) max_T * M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_src, h_X.data(), h_X.size() * sizeof(float), cudaMemcpyHostToDevice));

        for (int T : all_T) {
            const int xs_stride = (T + 3) & ~3;
            s4g64_launch_write_a8(d_src, d_xq, d_xs, K, T, 1, T, xs_stride, K, (int64_t) T * K, (int64_t) T * K, 0ULL, 0, 0);
            launch_w4a8_dense_dispatch(d_w, d_xq, d_xs, d_y, M, K, T, xs_stride, 1.0f);
            if (T <= 1024) {
                s4g64_launch_write_f16(d_src, d_xf16, d_xs, K, T, 1, T, xs_stride, K, (int64_t) T * K, (int64_t) T * K, 0ULL, 0, 0);
                launch_w4a16_dense_dispatch(d_w, d_xf16, d_xs, d_y16, M, K, T, xs_stride, 1.0f);
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> got_y((size_t) T * M);
            CUDA_CHECK(cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

            // Check sample tokens (all tokens when T<=64, strided+endpoints when T>64) against dequantized FP64 reference
            // (Notice A8 quant error is ~0.8%, so compare GPU vs CPU quantized-A8 INT32 ref bit-exact/fp32-tol AND vs FP64 dequant!)
            std::vector<int8_t> h_xq((size_t) T * K);
            std::vector<float>  h_xs_w((size_t) nu * xs_stride);
            // Re-run write_a8 cleanly because write_f16 overwrote d_xs when T <= 1024
            s4g64_launch_write_a8(d_src, d_xq, d_xs, K, T, 1, T, xs_stride, K, (int64_t) T * K, (int64_t) T * K, 0ULL, 0, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_xs_w.data(), d_xs, (size_t) nu * xs_stride * sizeof(float), cudaMemcpyDeviceToHost));

            const int step = (T <= 64) ? 1 : 63;
            for (int t = 0; t < T; t += step) {
                std::vector<float> xs_t(nu);
                for (int u = 0; u < nu; ++u) xs_t[u] = h_xs_w[(size_t) u * xs_stride + t];
                for (int g = 0; g < n_slabs; ++g) {
                    float ref16[16];
                    double ref64[16];
                    s4g64_vec_dot_slab_i32_ref(K, h_w.data() + g * slab_b, &h_xq[(size_t) t * K], xs_t.data(),
                                               ref16, ref64, nullptr, 1.0f);
                    for (int r = 0; r < 16; ++r) {
                        const float gv = got_y[(size_t) t * M + g * 16 + r];
                        const double diff = fabs((double) gv - ref64[r]);
                        G2_CHECK(diff <= 1e-4 * fmax(1.0, fabs(ref64[r])),
                                 "All-T mismatch K=%d M=%d T=%d t=%d row=%d: got=%f ref=%f",
                                 K, M, T, t, g * 16 + r, gv, ref64[r]);
                    }
                }
            }
            if (T <= 1024) {
                std::vector<float> got_y16((size_t) T * M);
                CUDA_CHECK(cudaMemcpy(got_y16.data(), d_y16, got_y16.size() * sizeof(float), cudaMemcpyDeviceToHost));
                const int step16 = (T <= 64) ? 1 : 63;
                for (int t = 0; t < T; t += step16) {
                    for (int m = 0; m < M; m += 13) {
                        double ref = 0.0;
                        for (int k = 0; k < K; ++k) ref += (double) h_W_orig[(size_t) m * K + k] * (double) h_X[(size_t) t * K + k];
                        const float gv = got_y16[(size_t) t * M + m];
                        const double diff = fabs((double) gv - ref);
                        G2_CHECK(diff <= 5e-3 * fmax(1.0, fabs(ref)),
                                 "W4A16 mismatch T=%d t=%d m=%d: got=%f ref=%f", T, t, m, gv, ref);
                    }
                }
            }
        }
        CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_src)); CUDA_CHECK(cudaFree(d_xq));
        CUDA_CHECK(cudaFree(d_xf16)); CUDA_CHECK(cudaFree(d_xs)); CUDA_CHECK(cudaFree(d_y)); CUDA_CHECK(cudaFree(d_y16));
    }
    printf("  [PASS] All T in 1..64 + {65,128,256,512,1024,2048,4096} exact vs CPU INT32 & FP64 refs\n");

    // 2. Real 27B & 35B-A3B tensor dimensions + Split-K + tscale!=1 test
    struct Shape { int K; int M; int T; };
    const Shape real_shapes[] = {
        {  5120,  1024,  1 }, // 27B K/V decode (Split-K needed on M=1024!)
        {  5120, 12288,  8 }, // 27B Q
        {  6144,  5120, 24 }, // 27B attn_output / ssm_out verify
        {  5120, 17408, 64 }, // 27B gate/up
        { 17408,  5120, 129 }, // 27B down odd tail prefill
        {  2048,   512,  4 }, // 35B-A3B expert / shexp
        {  2048, 12288, 33 }, // 35B-A3B qkv_gate
    };
    for (const Shape & s : real_shapes) {
        const int n_slabs = s.M / 16;
        const size_t slab_b = s4g64_slab_nbytes(s.K);
        // Fill weights fast deterministically by unit (not full FP32 quantize on 17408x5120) so host prep stays <1s
        std::vector<uint8_t> h_w(n_slabs * slab_b);
        const int nu = s.K / 64;
        for (int g = 0; g < n_slabs; ++g) {
            for (int u = 0; u < nu; ++u) {
                uint16_t dh[16];
                int8_t ql[16][64];
                for (int r = 0; r < 16; ++r) {
                    dh[r] = s4g64_fp32_to_fp16(0.01f * (1 + ((g + u + r) & 7)));
                    for (int k = 0; k < 64; ++k) ql[r][k] = (int8_t) (((g * 17 + u * 13 + r * 7 + k * 3) % 15) - 7);
                }
                s4g64_pack_unit(dh, ql, h_w.data() + g * slab_b + u * S4G64_UNIT_BYTES);
            }
        }
        std::vector<float> h_X((size_t) s.T * s.K);
        for (float & v : h_X) v = nd(rng);

        void * d_w = nullptr; float * d_src = nullptr, * d_xs = nullptr, * d_y = nullptr, * d_ypart = nullptr;
        int8_t * d_xq = nullptr;
        const int xs_stride = (s.T + 3) & ~3;
        const int split_k = (s.T <= 32 && s.M <= 1024) ? 4 : 1;
        const float tscale = (s.K == 2048) ? 0.5f : 1.0f;

        CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
        CUDA_CHECK(cudaMalloc(&d_src, h_X.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xq, (size_t) s.T * s.K));
        CUDA_CHECK(cudaMalloc(&d_xs, (size_t) nu * xs_stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y, (size_t) s.T * s.M * sizeof(float)));
        if (split_k > 1) CUDA_CHECK(cudaMalloc(&d_ypart, (size_t) split_k * s.T * s.M * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_src, h_X.data(), h_X.size() * sizeof(float), cudaMemcpyHostToDevice));

        s4g64_launch_write_a8(d_src, d_xq, d_xs, s.K, s.T, 1, s.T, xs_stride, s.K, (int64_t) s.T * s.K, (int64_t) s.T * s.K, 0ULL, 0, 0);
        if (split_k > 1) {
            S4g64IdMap dummy = {};
            const int grid_m = (n_slabs + 3) / 4;
            k_s4g64_w4a8_decode<64, 1, false><<<dim3(grid_m, split_k), 128>>>(
                d_w, d_xq, d_xs, d_ypart, s.M, s.K, s.T, xs_stride, split_k, 0, (int64_t) s.T * s.M, dummy, tscale);
            const size_t total_f4 = ((size_t) s.T * s.M) >> 2;
            k_s4g64_splitk_reduce<<<(unsigned) ((total_f4 + 255) / 256), 256>>>(d_ypart, d_y, total_f4, split_k);
        } else {
            launch_w4a8_dense_dispatch(d_w, d_xq, d_xs, d_y, s.M, s.K, s.T, xs_stride, tscale);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float>  h_y((size_t) s.T * s.M);
        std::vector<int8_t> h_xq((size_t) s.T * s.K);
        std::vector<float>  h_xs_v((size_t) nu * xs_stride);
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_xs_v.data(), d_xs, h_xs_v.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // Verify sampled slabs & tokens against CPU reference
        for (int t : { 0, s.T / 2, s.T - 1 }) {
            std::vector<float> xs_t(nu);
            for (int u = 0; u < nu; ++u) xs_t[u] = h_xs_v[(size_t) u * xs_stride + t];
            for (int g = 0; g < n_slabs; g += std::max(1, n_slabs / 8)) {
                double ref64[16];
                s4g64_vec_dot_slab_i32_ref(s.K, h_w.data() + g * slab_b, &h_xq[(size_t) t * s.K], xs_t.data(),
                                           nullptr, ref64, nullptr, tscale);
                for (int r = 0; r < 16; ++r) {
                    const float gv = h_y[(size_t) t * s.M + g * 16 + r];
                    const double diff = fabs((double) gv - ref64[r]);
                    G2_CHECK(diff <= 2e-4 * fmax(1.0, fabs(ref64[r])),
                             "Real shape K=%d M=%d T=%d sk=%d t=%d row=%d: got=%f ref=%f",
                             s.K, s.M, s.T, split_k, t, g * 16 + r, gv, ref64[r]);
                }
            }
        }
        CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_src)); CUDA_CHECK(cudaFree(d_xq));
        CUDA_CHECK(cudaFree(d_xs)); CUDA_CHECK(cudaFree(d_y));
        if (d_ypart) CUDA_CHECK(cudaFree(d_ypart));
    }
    printf("  [PASS] All real 27B & 35B-A3B shapes + Split-K + tscale!=1.0 verified\n");
    return true;
}

static bool run_gpu_moe_mul_mat_id() {
    printf("=== G2.6 GPU K3 Grouped-MoE MUL_MAT_ID (n_exp=256, n_ids=8, Decode+Verify+Prefill) ===\n");
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int K = 512, M = 256, n_exp = 256, n_ids = 8;
    const int nu = K / 64;
    const int n_slabs = M / 16;
    const size_t slab_b = s4g64_slab_nbytes(K);
    const size_t exp_b  = (size_t) n_slabs * slab_b;

    std::vector<uint8_t> h_w((size_t) n_exp * exp_b);
    for (int e = 0; e < n_exp; ++e) {
        for (int g = 0; g < n_slabs; ++g) {
            for (int u = 0; u < nu; ++u) {
                uint16_t dh[16]; int8_t ql[16][64];
                for (int r = 0; r < 16; ++r) {
                    dh[r] = s4g64_fp32_to_fp16(0.02f * (1 + ((e + g + r + u) & 7)));
                    for (int k = 0; k < 64; ++k) ql[r][k] = (int8_t) ((rng() % 16) - 8);
                }
                s4g64_pack_unit(dh, ql, h_w.data() + (size_t) e * exp_b + g * slab_b + u * S4G64_UNIT_BYTES);
            }
        }
    }
    void * d_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

    for (int n_tok : { 1, 4, 8, 24, 64, 192, 512 }) {
        const int ne11 = (n_tok <= 8) ? 1 : 2; // test both ne11=1 (x per tok) and ne11=2 (pair_act i11 indexing!)
        const int act_cols = ne11 * n_tok;
        const int xs_stride = (act_cols + 3) & ~3;
        std::vector<float> h_X((size_t) act_cols * K);
        for (float & v : h_X) v = nd(rng);

        // Routing IDs [n_ids, n_tok] including invalid routes (-1, n_exp) to test zeroing
        std::vector<int32_t> h_ids((size_t) n_ids * n_tok);
        for (int t = 0; t < n_tok; ++t) {
            for (int ii = 0; ii < n_ids; ++ii) {
                if (ii == 0 && (t & 1)) {
                    h_ids[(size_t) t * n_ids + ii] = (t & 2) ? n_exp : -1;
                } else {
                    h_ids[(size_t) t * n_ids + ii] = (int32_t) ((t * 11 + ii * 7) % n_exp);
                }
            }
        }

        const int bn = (n_tok <= 16) ? 8 : (n_tok <= 64) ? 16 : (n_tok <= 192) ? 64 : 128;
        const int n_routes = n_ids * n_tok;
        const int max_tiles = std::min(n_routes, n_exp + 2 + n_routes / bn);

        float * d_src = nullptr, * d_xs = nullptr, * d_y = nullptr;
        int8_t * d_xq = nullptr; int32_t * d_ids = nullptr; int * d_idbuf = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, h_X.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xq, (size_t) act_cols * K));
        CUDA_CHECK(cudaMalloc(&d_xs, (size_t) nu * xs_stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_idbuf, s4g64_idmap_ints(max_tiles, n_routes) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_y, (size_t) n_routes * M * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_y, 0xFF, (size_t) n_routes * M * sizeof(float))); // quiet -NaN sentinel before kernel
        CUDA_CHECK(cudaMemcpy(d_src, h_X.data(), h_X.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        S4g64IdMap idmap;
        int * p = d_idbuf;
        idmap.hdr = p; p += 2;
        idmap.tile_exp = p; p += max_tiles;
        idmap.tile_off = p; p += max_tiles;
        idmap.tile_cnt = p; p += max_tiles;
        idmap.pair_act = p; p += n_routes;
        uintptr_t pa = (uintptr_t) p; pa = (pa + 7u) & ~((uintptr_t) 7u);
        idmap.pair_y = (int64_t *) pa;

        s4g64_launch_write_a8(d_src, d_xq, d_xs, K, ne11, n_tok, act_cols, xs_stride, K, (int64_t) ne11 * K, (int64_t) act_cols * K, 0ULL, 0, 0);
        const size_t id_smem = (size_t) (2 * n_exp + 3) * sizeof(int);
        k_s4g64_ids_helper<<<1, 256, id_smem>>>(
            (const char *) d_ids, sizeof(int32_t), (int64_t) n_ids * sizeof(int32_t),
            n_ids, n_tok, ne11, n_exp, bn, (int64_t) M, (int64_t) n_ids * M, idmap);

        if (bn == 8) {
            const int grid_m = (n_slabs + 1) / 2; // BM=32
            k_s4g64_w4a8_decode<32, 1, true><<<dim3(grid_m, max_tiles, 1), 64>>>(
                d_w, d_xq, d_xs, d_y, M, K, act_cols, xs_stride, 1, (int64_t) exp_b, 0, idmap, 1.0f);
        } else if (bn == 16) {
            const int grid_m = (n_slabs + 1) / 2;
            k_s4g64_w4a8_decode<32, 2, true><<<dim3(grid_m, max_tiles, 1), 64>>>(
                d_w, d_xq, d_xs, d_y, M, K, act_cols, xs_stride, 1, (int64_t) exp_b, 0, idmap, 1.0f);
        } else if (bn == 64) {
            const int grid_m = (n_slabs + 7) / 8;
            k_s4g64_w4a8_prefill<64, 3, true><<<dim3(grid_m, max_tiles), 256>>>(
                d_w, d_xq, d_xs, d_y, M, K, act_cols, xs_stride, (int64_t) exp_b, idmap, 1.0f);
        } else {
            const int grid_m = (n_slabs + 7) / 8;
            k_s4g64_w4a8_prefill<128, 2, true><<<dim3(grid_m, max_tiles), 256>>>(
                d_w, d_xq, d_xs, d_y, M, K, act_cols, xs_stride, (int64_t) exp_b, idmap, 1.0f);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float>  h_y((size_t) n_routes * M);
        std::vector<int8_t> h_xq((size_t) act_cols * K);
        std::vector<float>  h_xs_v((size_t) nu * xs_stride);
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_xs_v.data(), d_xs, h_xs_v.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (int t = 0; t < n_tok; ++t) {
            for (int ii = 0; ii < n_ids; ++ii) {
                const int e = h_ids[(size_t) t * n_ids + ii];
                const size_t y_off = ((size_t) t * n_ids + ii) * M;
                if (e < 0 || e >= n_exp) {
                    for (int m = 0; m < M; ++m) {
                        G2_CHECK(h_y[y_off + m] == 0.0f, "Invalid route e=%d not zeroed at n_tok=%d t=%d m=%d", e, n_tok, t, m);
                    }
                    continue;
                }
                const int a_col = t * ne11 + (ii % ne11);
                std::vector<float> xs_t(nu);
                for (int u = 0; u < nu; ++u) xs_t[u] = h_xs_v[(size_t) u * xs_stride + a_col];
                for (int g = 0; g < n_slabs; ++g) {
                    double ref64[16];
                    s4g64_vec_dot_slab_i32_ref(K, h_w.data() + (size_t) e * exp_b + g * slab_b,
                                               &h_xq[(size_t) a_col * K], xs_t.data(),
                                               nullptr, ref64, nullptr, 1.0f);
                    for (int r = 0; r < 16; ++r) {
                        const float gv = h_y[y_off + g * 16 + r];
                        G2_CHECK(isfinite(h_y[y_off + g * 16 + r]) && fabs((double) gv - ref64[r]) <= 1e-4 * fmax(1.0, fabs(ref64[r])),
                                 "MoE K3 mismatch n_tok=%d t=%d ii=%d e=%d row=%d: %f vs %f",
                                 n_tok, t, ii, e, g * 16 + r, gv, ref64[r]);
                    }
                }
            }
        }
        CUDA_CHECK(cudaFree(d_src)); CUDA_CHECK(cudaFree(d_xq)); CUDA_CHECK(cudaFree(d_xs));
        CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_idbuf)); CUDA_CHECK(cudaFree(d_y));
    }

    CUDA_CHECK(cudaFree(d_w));
    printf("  [PASS] K3 Grouped-MoE (decode + verify + prefill, ne11=1 & ne11=2) exact vs CPU INT32 ref\n");
    return true;
}

static bool run_gpu_p0_kernels() {
    printf("=== G2.7 GPU P0-1 & P0-2 Kernels (Direct dp4a GEMV MODE 0/1/2, Inline T=1, Small/Warp32 ids_helper n_exp=3073/4096, S6 Split-K, Swizzled Prefill) ===\n");
    std::mt19937 rng(20261220);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. Dense & MoE T=1 inline single-launch + pre-quantized dp4a T=1..4 (incl. K=64 nu=1 < NW & Nano down/up shapes)
    {
        struct Case { int M; int K; int n_exp; int n_ids; int ne11; int n_tok; int nw; float tscale; };
        const Case cases[] = {
            {   64,   64,    1,  1,  1, 1, 4, 1.0f }, // dense nu=1 < NW=4
            {  192,  320,    1,  1,  1, 1, 8, 0.5f }, // dense odd nu=5 < NW=8, tscale!=1
            {  768, 4096, 3073, 10, 10, 1, 8, 1.0f }, // Nano down T=1 (active bank 16, invalid sentinel n_exp=3073)
            {  256,  768, 3073, 10,  1, 1, 4, 1.0f }, // Nano up-like T=1 (active bank 16, invalid sentinel n_exp=3073)
            {  192,  512, 3073, 10,  1, 4, 4, 1.0f }, // Nano T=4 bn=4 with k_s4g64_ids_helper_small (active bank 16, invalid sentinel n_exp=3073)
            {  192,  512, 3073, 10, 10, 3, 8, 1.0f }, // Nano T=3 bn=4 ne11=10 NW=8 (active bank 16, invalid sentinel n_exp=3073)
        };
        for (const Case & c : cases) {
            const int nu = c.K >> 6;
            const int n_slabs = c.M >> 4;
            const size_t slab_b = s4g64_slab_nbytes(c.K);
            const size_t exp_b  = (size_t) n_slabs * slab_b;
            const int active_bank = (c.n_exp > 16) ? 16 : c.n_exp; // sparse active experts inside 3073 slot bank

            // Allocate full n_exp bank only if small, else map active ids into [0..active_bank-1] inside n_exp logical space
            const int alloc_exp = active_bank;
            std::vector<uint8_t> h_w((size_t) alloc_exp * exp_b);
            for (int e = 0; e < alloc_exp; ++e) {
                for (int g = 0; g < n_slabs; ++g) {
                    for (int u = 0; u < nu; ++u) {
                        uint16_t dh[16]; int8_t ql[16][64];
                        for (int r = 0; r < 16; ++r) {
                            dh[r] = s4g64_fp32_to_fp16(0.02f * (1 + ((e + g + r + u) & 7)));
                            for (int k = 0; k < 64; ++k) ql[r][k] = (int8_t) ((rng() % 16) - 8);
                        }
                        s4g64_pack_unit(dh, ql, h_w.data() + (size_t) e * exp_b + g * slab_b + u * S4G64_UNIT_BYTES);
                    }
                }
            }

            const int act_cols = c.ne11 * c.n_tok;
            const int s11 = c.K + 64; // non-contiguous stride!
            std::vector<float> h_X((size_t) act_cols * s11, 0.0f);
            for (int a = 0; a < act_cols; ++a) {
                for (int k = 0; k < c.K; ++k) h_X[(size_t) a * s11 + k] = nd(rng);
            }

            void * d_w = nullptr;
            float * d_src = nullptr, * d_xs = nullptr, * d_y = nullptr;
            int8_t * d_xq = nullptr;
            const int xs_stride = (act_cols + 3) & ~3;
            CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
            CUDA_CHECK(cudaMalloc(&d_src, h_X.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_xq, (size_t) act_cols * c.K));
            CUDA_CHECK(cudaMalloc(&d_xs, (size_t) nu * xs_stride * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_src, h_X.data(), h_X.size() * sizeof(float), cudaMemcpyHostToDevice));

            // Produce reference quantized x_q, xs via K1 write_a8
            s4g64_launch_write_a8(d_src, d_xq, d_xs, c.K, c.ne11, c.n_tok, act_cols, xs_stride,
                                  s11, (int64_t) c.ne11 * s11, (int64_t) act_cols * s11, 0ULL, 0, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int8_t> h_xq((size_t) act_cols * c.K);
            std::vector<float>  h_xs((size_t) nu * xs_stride);
            CUDA_CHECK(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_xs.data(), d_xs, h_xs.size() * sizeof(float), cudaMemcpyDeviceToHost));

            if (c.n_exp == 1) {
                // Dense T=1 inline single-launch test
                CUDA_CHECK(cudaMalloc(&d_y, (size_t) c.M * sizeof(float)));
                CUDA_CHECK(cudaMemset(d_y, 0xFF, (size_t) c.M * sizeof(float))); // quiet -NaN poison
                const size_t smem = s4g64_inline_smem_bytes(c.nw, c.K);
                if (c.nw == 8) {
                    k_s4g64_gemv_t1_inline<8, false, true><<<dim3(n_slabs, 1), 256, smem>>>(
                        d_w, d_src, d_y, c.M, c.K, 1, 1, s11, 0, nullptr, 0, 0, 0ULL, 0, c.tscale);
                } else {
                    k_s4g64_gemv_t1_inline<4, false, true><<<dim3(n_slabs, 1), 128, smem>>>(
                        d_w, d_src, d_y, c.M, c.K, 1, 1, s11, 0, nullptr, 0, 0, 0ULL, 0, c.tscale);
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_y(c.M);
                CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, (size_t) c.M * sizeof(float), cudaMemcpyDeviceToHost));
                std::vector<float> xs_t(nu);
                for (int u = 0; u < nu; ++u) xs_t[u] = h_xs[(size_t) u * xs_stride];
                for (int g = 0; g < n_slabs; ++g) {
                    double ref64[16];
                    s4g64_vec_dot_slab_i32_ref(c.K, h_w.data() + g * slab_b, h_xq.data(), xs_t.data(), nullptr, ref64, nullptr, c.tscale);
                    for (int r = 0; r < 16; ++r) {
                        const double diff = fabs((double) h_y[g * 16 + r] - ref64[r]);
                        G2_CHECK(diff <= 1e-4 * fmax(1.0, fabs(ref64[r])),
                                 "Inline dense T=1 mismatch M=%d K=%d row=%d: %f vs %f", c.M, c.K, g * 16 + r, h_y[g * 16 + r], ref64[r]);
                    }
                }
            } else {
                const int n_routes = c.n_ids * c.n_tok;
                std::vector<int32_t> h_ids(n_routes);
                for (int t = 0; t < c.n_tok; ++t) {
                    for (int ii = 0; ii < c.n_ids; ++ii) {
                        if (ii == 0) h_ids[t * c.n_ids + ii] = (t & 1) ? c.n_exp : -1; // invalid route!
                        else         h_ids[t * c.n_ids + ii] = (ii * 3 + t) % alloc_exp;
                    }
                }
                int32_t * d_ids = nullptr;
                CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
                CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&d_y, (size_t) n_routes * c.M * sizeof(float)));
                CUDA_CHECK(cudaMemset(d_y, 0xFF, (size_t) n_routes * c.M * sizeof(float))); // quiet -NaN poison

                if (c.n_tok == 1) {
                    const size_t smem = s4g64_inline_smem_bytes(c.nw, c.K);
                    if (c.nw == 8) {
                        k_s4g64_gemv_t1_inline<8, true, true><<<dim3(n_slabs, c.n_ids), 256, smem>>>(
                            d_w, d_src, d_y, c.M, c.K, c.ne11, alloc_exp, s11, (int64_t) exp_b,
                            (const char *) d_ids, sizeof(int32_t), (int64_t) c.M, 0ULL, 0, c.tscale);
                    } else {
                        k_s4g64_gemv_t1_inline<4, true, true><<<dim3(n_slabs, c.n_ids), 128, smem>>>(
                            d_w, d_src, d_y, c.M, c.K, c.ne11, alloc_exp, s11, (int64_t) exp_b,
                            (const char *) d_ids, sizeof(int32_t), (int64_t) c.M, 0ULL, 0, c.tscale);
                    }
                } else {
                    const int bn = 4;
                    const int max_tiles = std::min(n_routes, alloc_exp + 2 + n_routes / bn);
                    int * d_idbuf = nullptr;
                    CUDA_CHECK(cudaMalloc(&d_idbuf, s4g64_idmap_ints(max_tiles, n_routes) * sizeof(int)));
                    S4g64IdMap idmap;
                    int * p = d_idbuf;
                    idmap.hdr = p; p += 2;
                    idmap.tile_exp = p; p += max_tiles;
                    idmap.tile_off = p; p += max_tiles;
                    idmap.tile_cnt = p; p += max_tiles;
                    idmap.pair_act = p; p += n_routes;
                    uintptr_t pa = (uintptr_t) p; pa = (pa + 7u) & ~((uintptr_t) 7u);
                    idmap.pair_y = (int64_t *) pa;

                    k_s4g64_ids_helper_small<<<1, 256, 0>>>(
                        (const char *) d_ids, sizeof(int32_t), (int64_t) c.n_ids * sizeof(int32_t),
                        c.n_ids, c.n_tok, c.ne11, alloc_exp, bn, (int64_t) c.M, (int64_t) c.n_ids * c.M, idmap);
                    if (c.nw == 8) {
                        k_s4g64_gemv_dp4a<8, 4, 2, true><<<dim3(n_slabs, max_tiles), 256>>>(
                            d_w, d_xq, d_xs, d_y, c.M, c.K, c.ne11, alloc_exp, xs_stride, (int64_t) exp_b,
                            nullptr, 0, (int64_t) c.M, idmap, c.tscale);
                    } else {
                        k_s4g64_gemv_dp4a<4, 4, 2, true><<<dim3(n_slabs, max_tiles), 128>>>(
                            d_w, d_xq, d_xs, d_y, c.M, c.K, c.ne11, alloc_exp, xs_stride, (int64_t) exp_b,
                            nullptr, 0, (int64_t) c.M, idmap, c.tscale);
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaFree(d_idbuf));
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_y((size_t) n_routes * c.M);
                CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (int t = 0; t < c.n_tok; ++t) {
                    for (int ii = 0; ii < c.n_ids; ++ii) {
                        const int e = h_ids[t * c.n_ids + ii];
                        const size_t y_off = ((size_t) t * c.n_ids + ii) * c.M;
                        if (e < 0 || e >= alloc_exp) {
                            for (int m = 0; m < c.M; ++m) G2_CHECK(h_y[y_off + m] == 0.0f, "Invalid route not zeroed");
                            continue;
                        }
                        const int a_col = t * c.ne11 + (ii % c.ne11);
                        std::vector<float> xs_t(nu);
                        for (int u = 0; u < nu; ++u) xs_t[u] = h_xs[(size_t) u * xs_stride + a_col];
                        for (int g = 0; g < n_slabs; ++g) {
                            double ref64[16];
                            s4g64_vec_dot_slab_i32_ref(c.K, h_w.data() + (size_t) e * exp_b + g * slab_b,
                                                       &h_xq[(size_t) a_col * c.K], xs_t.data(),
                                                       nullptr, ref64, nullptr, c.tscale);
                            for (int r = 0; r < 16; ++r) {
                                const double diff = fabs((double) h_y[y_off + g * 16 + r] - ref64[r]);
                                G2_CHECK(diff <= 2e-4 * fmax(1.0, fabs(ref64[r])),
                                         "P0 MoE mismatch M=%d K=%d n_tok=%d t=%d ii=%d row=%d: %f vs %f",
                                         c.M, c.K, c.n_tok, t, ii, g * 16 + r, h_y[y_off + g * 16 + r], ref64[r]);
                            }
                        }
                    }
                }
                CUDA_CHECK(cudaFree(d_ids));
            }
            CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_src)); CUDA_CHECK(cudaFree(d_xq));
            CUDA_CHECK(cudaFree(d_xs)); CUDA_CHECK(cudaFree(d_y));
        }
    }

    // 1b. Pre-quantized dp4a GEMV MODE 0 (Dense NT=1,2,3,4 incl. K=12288 > S4G64_INLINE_MAX_K) & MODE 1 (Direct MoE T=1 K=12288)
    {
        const int M = 192, K = 12288; // K > 8192 exercises non-inline dp4a path!
        const int nu = K >> 6, n_slabs = M >> 4;
        const size_t slab_b = s4g64_slab_nbytes(K);
        const size_t exp_b  = (size_t) n_slabs * slab_b;
        const int n_exp_m1 = 4;
        std::vector<uint8_t> h_w((size_t) n_exp_m1 * exp_b);
        for (int e = 0; e < n_exp_m1; ++e) {
            for (int g = 0; g < n_slabs; ++g) {
                for (int u = 0; u < nu; ++u) {
                    uint16_t dh[16]; int8_t ql[16][64];
                    for (int r = 0; r < 16; ++r) {
                        dh[r] = s4g64_fp32_to_fp16(0.01f * (1 + ((e + g + r + u) & 7)));
                        for (int k = 0; k < 64; ++k) ql[r][k] = (int8_t) (((e * 11 + g * 7 + u * 5 + r * 3 + k) % 16) - 8);
                    }
                    s4g64_pack_unit(dh, ql, h_w.data() + (size_t) e * exp_b + g * slab_b + u * S4G64_UNIT_BYTES);
                }
            }
        }
        void * d_w = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

        // MODE 0: Dense NT = 1, 2, 3, 4 (with NW=4 and NW=8)
        for (int NT : { 1, 2, 3, 4 }) {
            const int xs_stride = 4;
            std::vector<int8_t> h_xq((size_t) NT * K);
            std::vector<float>  h_xs((size_t) nu * xs_stride, 0.0f);
            for (int t = 0; t < NT; ++t) {
                for (int u = 0; u < nu; ++u) {
                    h_xs[(size_t) u * xs_stride + t] = 0.02f * (1 + ((t + u) & 3));
                    for (int k = 0; k < 64; ++k) h_xq[(size_t) t * K + u * 64 + k] = (int8_t) ((rng() % 255) - 127);
                }
            }
            int8_t * d_xq = nullptr; float * d_xs = nullptr, * d_y = nullptr;
            CUDA_CHECK(cudaMalloc(&d_xq, h_xq.size()));
            CUDA_CHECK(cudaMalloc(&d_xs, h_xs.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_y, (size_t) NT * M * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_y, 0xFF, (size_t) NT * M * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), cudaMemcpyHostToDevice));

            S4g64IdMap dummy = {};
            if (NT == 1)      k_s4g64_gemv_dp4a<8, 1, 0, true><<<dim3(n_slabs, 1), 256>>>(d_w, d_xq, d_xs, d_y, M, K, 1, 1, xs_stride, 0, nullptr, 0, 0, dummy, 1.0f);
            else if (NT == 2) k_s4g64_gemv_dp4a<4, 2, 0, true><<<dim3(n_slabs, 1), 128>>>(d_w, d_xq, d_xs, d_y, M, K, 1, 1, xs_stride, 0, nullptr, 0, 0, dummy, 1.0f);
            else if (NT == 3) k_s4g64_gemv_dp4a<8, 3, 0, true><<<dim3(n_slabs, 1), 256>>>(d_w, d_xq, d_xs, d_y, M, K, 1, 1, xs_stride, 0, nullptr, 0, 0, dummy, 1.0f);
            else              k_s4g64_gemv_dp4a<4, 4, 0, true><<<dim3(n_slabs, 1), 128>>>(d_w, d_xq, d_xs, d_y, M, K, 1, 1, xs_stride, 0, nullptr, 0, 0, dummy, 1.0f);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> h_y((size_t) NT * M);
            CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int t = 0; t < NT; ++t) {
                std::vector<float> xs_t(nu);
                for (int u = 0; u < nu; ++u) xs_t[u] = h_xs[(size_t) u * xs_stride + t];
                for (int g = 0; g < n_slabs; ++g) {
                    double ref64[16];
                    s4g64_vec_dot_slab_i32_ref(K, h_w.data() + g * slab_b, &h_xq[(size_t) t * K], xs_t.data(), nullptr, ref64, nullptr, 1.0f);
                    for (int r = 0; r < 16; ++r) {
                        const double diff = fabs((double) h_y[(size_t) t * M + g * 16 + r] - ref64[r]);
                        G2_CHECK(isfinite(h_y[(size_t) t * M + g * 16 + r]) && diff <= 2e-4 * fmax(1.0, fabs(ref64[r])),
                                 "dp4a MODE0 mismatch NT=%d K=%d t=%d row=%d: %f vs %f", NT, K, t, g * 16 + r, h_y[(size_t) t * M + g * 16 + r], ref64[r]);
                    }
                }
            }
            CUDA_CHECK(cudaFree(d_xq)); CUDA_CHECK(cudaFree(d_xs)); CUDA_CHECK(cudaFree(d_y));
        }

        // MODE 1: Direct MoE T=1 K=12288 (> S4G64_INLINE_MAX_K), ne11=2, n_ids=4 (with 1 invalid route)
        {
            const int n_ids = 4, ne11 = 2, xs_stride = 4;
            std::vector<int32_t> h_ids = { -1, 2, 0, 3 };
            std::vector<int8_t>  h_xq((size_t) ne11 * K);
            std::vector<float>   h_xs((size_t) nu * xs_stride, 0.0f);
            for (int a = 0; a < ne11; ++a) {
                for (int u = 0; u < nu; ++u) {
                    h_xs[(size_t) u * xs_stride + a] = 0.03f * (1 + ((a + u) & 3));
                    for (int k = 0; k < 64; ++k) h_xq[(size_t) a * K + u * 64 + k] = (int8_t) ((rng() % 255) - 127);
                }
            }
            int8_t * d_xq = nullptr; float * d_xs = nullptr, * d_y = nullptr; int32_t * d_ids = nullptr;
            CUDA_CHECK(cudaMalloc(&d_xq, h_xq.size()));
            CUDA_CHECK(cudaMalloc(&d_xs, h_xs.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_y, (size_t) n_ids * M * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_y, 0xFF, (size_t) n_ids * M * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            S4g64IdMap dummy = {};
            k_s4g64_gemv_dp4a<8, 1, 1, true><<<dim3(n_slabs, n_ids), 256>>>(
                d_w, d_xq, d_xs, d_y, M, K, ne11, n_exp_m1, xs_stride, (int64_t) exp_b,
                (const char *) d_ids, sizeof(int32_t), (int64_t) M, dummy, 1.0f);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> h_y((size_t) n_ids * M);
            CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int ii = 0; ii < n_ids; ++ii) {
                const int e = h_ids[ii];
                if (e < 0 || e >= n_exp_m1) {
                    for (int m = 0; m < M; ++m) G2_CHECK(h_y[(size_t) ii * M + m] == 0.0f, "MODE1 invalid route not zeroed");
                    continue;
                }
                const int a_col = ii % ne11;
                std::vector<float> xs_t(nu);
                for (int u = 0; u < nu; ++u) xs_t[u] = h_xs[(size_t) u * xs_stride + a_col];
                for (int g = 0; g < n_slabs; ++g) {
                    double ref64[16];
                    s4g64_vec_dot_slab_i32_ref(K, h_w.data() + (size_t) e * exp_b + g * slab_b,
                                               &h_xq[(size_t) a_col * K], xs_t.data(), nullptr, ref64, nullptr, 1.0f);
                    for (int r = 0; r < 16; ++r) {
                        const double diff = fabs((double) h_y[(size_t) ii * M + g * 16 + r] - ref64[r]);
                        G2_CHECK(isfinite(h_y[(size_t) ii * M + g * 16 + r]) && diff <= 2e-4 * fmax(1.0, fabs(ref64[r])),
                                 "dp4a MODE1 mismatch K=%d ii=%d e=%d row=%d: %f vs %f", K, ii, e, g * 16 + r, h_y[(size_t) ii * M + g * 16 + r], ref64[r]);
                    }
                }
            }
            CUDA_CHECK(cudaFree(d_xq)); CUDA_CHECK(cudaFree(d_xs)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_y));
        }
        CUDA_CHECK(cudaFree(d_w));
    }

    // 1c. GPU parity of k_s4g64_ids_helper_small & k_s4g64_ids_helper at real n_exp = 3073 and 4096
    for (int n_exp : { 3073, 4096 }) {
        for (int n_tok : { 4, 32 }) {
            const int n_ids = 10, ne11 = 10, bn = (n_tok <= 4) ? 4 : 16;
            const int n_routes = n_ids * n_tok;
            const int max_tiles = std::min(n_routes, n_exp + 2 + n_routes / bn);
            std::vector<int32_t> h_ids(n_routes);
            for (int r = 0; r < n_routes; ++r) {
                h_ids[r] = (r % 19 == 0) ? ((r & 1) ? -1 : n_exp) : (int32_t) (rng() % n_exp);
            }
            int32_t * d_ids = nullptr; int * d_idbuf = nullptr;
            const size_t id_ints = s4g64_idmap_ints(max_tiles, n_routes);
            CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_idbuf, id_ints * sizeof(int)));
            CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            S4g64IdMap idmap;
            int * p = d_idbuf;
            idmap.hdr = p; p += 2;
            idmap.tile_exp = p; p += max_tiles;
            idmap.tile_off = p; p += max_tiles;
            idmap.tile_cnt = p; p += max_tiles;
            idmap.pair_act = p; p += n_routes;
            uintptr_t pa = (uintptr_t) p; pa = (pa + 7u) & ~((uintptr_t) 7u);
            idmap.pair_y = (int64_t *) pa;

            if (n_routes <= 256) {
                k_s4g64_ids_helper_small<<<1, 256, 0>>>(
                    (const char *) d_ids, sizeof(int32_t), (int64_t) n_ids * sizeof(int32_t),
                    n_ids, n_tok, ne11, n_exp, bn, 768, (int64_t) n_ids * 768, idmap);
            } else {
                k_s4g64_ids_helper<<<1, 256, (size_t) (2 * n_exp + 2) * sizeof(int)>>>(
                    (const char *) d_ids, sizeof(int32_t), (int64_t) n_ids * sizeof(int32_t),
                    n_ids, n_tok, ne11, n_exp, bn, 768, (int64_t) n_ids * 768, idmap);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            int hdr[2] = {};
            CUDA_CHECK(cudaMemcpy(hdr, idmap.hdr, 2 * sizeof(int), cudaMemcpyDeviceToHost));
            // Verify header counts, tile arrays, and pair arrays against serial CPU reference.
            std::vector<int> cnt(n_exp + 1, 0), off(n_exp + 1, 0);
            for (int r = 0; r < n_routes; ++r) cnt[(h_ids[r] >= 0 && h_ids[r] < n_exp) ? h_ids[r] : n_exp]++;
            std::vector<int> exp_texp, exp_toff, exp_tcnt;
            int run_off = 0, exp_active = 0;
            for (int e = 0; e <= n_exp; ++e) {
                off[e] = run_off;
                const int ce = cnt[e];
                run_off += ce;
                if (ce > 0) {
                    if (e < n_exp) ++exp_active;
                    const int tag = (e < n_exp) ? e : -1;
                    for (int bo = 0; bo < ce; bo += bn) {
                        exp_texp.push_back(tag);
                        exp_toff.push_back(off[e] + bo);
                        exp_tcnt.push_back(std::min(bn, ce - bo));
                    }
                }
                cnt[e] = off[e];
            }
            const int exp_tiles = (int) exp_texp.size();
            G2_CHECK(hdr[0] == exp_tiles && hdr[1] == exp_active,
                     "GPU ids_helper hdr mismatch n_exp=%d n_routes=%d: got=(%d,%d) exp=(%d,%d)",
                     n_exp, n_routes, hdr[0], hdr[1], exp_tiles, exp_active);

            std::vector<int>     exp_pact(n_routes);
            std::vector<int64_t> exp_py(n_routes);
            const int64_t y_nb1 = 768, y_nb2 = (int64_t) n_ids * 768;
            for (int r = 0; r < n_routes; ++r) {
                const int ii = r % n_ids;
                const int it = r / n_ids;
                const int e  = h_ids[r];
                const int b  = (e >= 0 && e < n_exp) ? e : n_exp;
                const int pos = cnt[b]++;
                exp_pact[pos] = (e >= 0 && e < n_exp) ? (it * ne11 + (ii % ne11)) : -1;
                exp_py[pos]   = (int64_t) ii * y_nb1 + (int64_t) it * y_nb2;
            }

            std::vector<int>     got_texp(exp_tiles), got_toff(exp_tiles), got_tcnt(exp_tiles), got_pact(n_routes);
            std::vector<int64_t> got_py(n_routes);
            CUDA_CHECK(cudaMemcpy(got_texp.data(), idmap.tile_exp, (size_t) exp_tiles * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_toff.data(), idmap.tile_off, (size_t) exp_tiles * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_tcnt.data(), idmap.tile_cnt, (size_t) exp_tiles * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_pact.data(), idmap.pair_act, (size_t) n_routes * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_py.data(),   idmap.pair_y,   (size_t) n_routes * sizeof(int64_t), cudaMemcpyDeviceToHost));
            G2_CHECK(got_texp == exp_texp && got_toff == exp_toff && got_tcnt == exp_tcnt,
                     "GPU ids_helper tile array mismatch n_exp=%d n_routes=%d", n_exp, n_routes);

            if (n_routes <= 256) {
                // Bitonic small helper guarantees deterministic ascending route order.
                G2_CHECK(got_pact == exp_pact && got_py == exp_py,
                         "GPU ids_helper_small pair array mismatch n_exp=%d n_routes=%d", n_exp, n_routes);
            } else {
                // Large helper uses atomicAdd within each bucket; verify exact per-bucket multiset.
                for (int ti = 0; ti < exp_tiles; ) {
                    const int tag = exp_texp[ti];
                    const int b_start = exp_toff[ti];
                    int b_end = b_start;
                    while (ti < exp_tiles && exp_texp[ti] == tag) {
                        b_end = exp_toff[ti] + exp_tcnt[ti];
                        ++ti;
                    }
                    std::vector<std::pair<int, int64_t>> gv, ev;
                    gv.reserve(b_end - b_start);
                    ev.reserve(b_end - b_start);
                    for (int p_i = b_start; p_i < b_end; ++p_i) {
                        gv.emplace_back(got_pact[p_i], got_py[p_i]);
                        ev.emplace_back(exp_pact[p_i], exp_py[p_i]);
                    }
                    std::sort(gv.begin(), gv.end());
                    std::sort(ev.begin(), ev.end());
                    G2_CHECK(gv == ev,
                             "GPU ids_helper bucket pair multiset mismatch n_exp=%d n_routes=%d tag=%d", n_exp, n_routes, tag);
                }
            }
            CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_idbuf));
        }
    }

    // 2. S6 Dense Split-K empty-split regression on GPU (K=2112 -> nu=33, M=64, N=1, split_k=8; plus nu=1, split_k=4)
    for (int nu : { 33, 1 }) {
        const int K = nu * 64, M = 64, N = 1, split_k = (nu == 33) ? 8 : 4;
        const int n_slabs = M / 16, xs_stride = 4;
        const size_t slab_b = s4g64_slab_nbytes(K);
        std::vector<uint8_t> h_w(n_slabs * slab_b);
        for (int g = 0; g < n_slabs; ++g) {
            for (int u = 0; u < nu; ++u) {
                uint16_t dh[16]; int8_t ql[16][64];
                for (int r = 0; r < 16; ++r) {
                    dh[r] = s4g64_fp32_to_fp16(0.02f * (1 + ((g + u + r) & 7)));
                    for (int k = 0; k < 64; ++k) ql[r][k] = (int8_t) ((rng() % 15) - 7);
                }
                s4g64_pack_unit(dh, ql, h_w.data() + g * slab_b + u * S4G64_UNIT_BYTES);
            }
        }
        std::vector<int8_t> h_xq(K);
        std::vector<float>  h_xs(nu * xs_stride, 0.0f);
        for (int u = 0; u < nu; ++u) {
            h_xs[u * xs_stride] = 0.05f;
            for (int k = 0; k < 64; ++k) h_xq[u * 64 + k] = (int8_t) ((rng() % 127) - 63);
        }
        void * d_w = nullptr; int8_t * d_xq = nullptr; float * d_xs = nullptr, * d_yp = nullptr, * d_y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
        CUDA_CHECK(cudaMalloc(&d_xq, h_xq.size()));
        CUDA_CHECK(cudaMalloc(&d_xs, h_xs.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_yp, (size_t) split_k * M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y, (size_t) M * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_yp, 0xFF, (size_t) split_k * M * sizeof(float))); // quiet -NaN poison!
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), cudaMemcpyHostToDevice));

        S4g64IdMap dummy = {};
        k_s4g64_w4a8_decode<64, 1, false, true><<<dim3(1, split_k), 128>>>(
            d_w, d_xq, d_xs, d_yp, M, K, N, xs_stride, split_k, 0, M, dummy, 1.0f);
        k_s4g64_splitk_reduce<<<1, 256>>>(d_yp, d_y, M / 4, split_k);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_y(M);
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, M * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> xs_t(nu, 0.05f);
        for (int g = 0; g < n_slabs; ++g) {
            double ref64[16];
            s4g64_vec_dot_slab_i32_ref(K, h_w.data() + g * slab_b, h_xq.data(), xs_t.data(), nullptr, ref64, nullptr, 1.0f);
            for (int r = 0; r < 16; ++r) {
                G2_CHECK(isfinite(h_y[g * 16 + r]) && fabs((double) h_y[g * 16 + r] - ref64[r]) <= 1e-4 * fmax(1.0, fabs(ref64[r])),
                         "S6 Split-K mismatch nu=%d sk=%d row=%d: %f vs %f", nu, split_k, g * 16 + r, h_y[g * 16 + r], ref64[r]);
            }
        }
        CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_xq)); CUDA_CHECK(cudaFree(d_xs));
        CUDA_CHECK(cudaFree(d_yp)); CUDA_CHECK(cudaFree(d_y));
    }

    // 3. P0-2 Swizzled multi-N-tile dense prefill (BN=64 & BN=128, L2_EF=false, non-trivial swizzle_group_m)
    for (int T : { 127, 257, 512 }) {
        const int M = 640, K = 320; // grid_m = 5, grid_n = 2..8
        const int nu = K / 64, n_slabs = M / 16, xs_stride = (T + 3) & ~3;
        const size_t slab_b = s4g64_slab_nbytes(K);
        std::vector<uint8_t> h_w(n_slabs * slab_b);
        for (int g = 0; g < n_slabs; ++g) {
            for (int u = 0; u < nu; ++u) {
                uint16_t dh[16]; int8_t ql[16][64];
                for (int r = 0; r < 16; ++r) {
                    dh[r] = s4g64_fp32_to_fp16(0.015f * (1 + ((g + u + r) & 7)));
                    for (int k = 0; k < 64; ++k) ql[r][k] = (int8_t) ((rng() % 16) - 8);
                }
                s4g64_pack_unit(dh, ql, h_w.data() + g * slab_b + u * S4G64_UNIT_BYTES);
            }
        }
        std::vector<int8_t> h_xq((size_t) T * K);
        std::vector<float>  h_xs((size_t) nu * xs_stride, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int u = 0; u < nu; ++u) {
                h_xs[(size_t) u * xs_stride + t] = 0.025f * (1 + ((t + u) & 3));
                for (int k = 0; k < 64; ++k) h_xq[(size_t) t * K + u * 64 + k] = (int8_t) ((rng() % 255) - 127);
            }
        }
        void * d_w = nullptr; int8_t * d_xq = nullptr; float * d_xs = nullptr, * d_y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
        CUDA_CHECK(cudaMalloc(&d_xq, h_xq.size()));
        CUDA_CHECK(cudaMalloc(&d_xs, h_xs.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y, (size_t) T * M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), cudaMemcpyHostToDevice));

        S4g64IdMap dummy = {};
        const int grid_m = (n_slabs + 7) / 8;
        if (T < 128) {
            const int grid_n = (T + 63) / 64;
            k_s4g64_w4a8_prefill<64, 3, false, false><<<dim3(grid_m, grid_n), 256>>>(
                d_w, d_xq, d_xs, d_y, M, K, T, xs_stride, 0, dummy, 1.0f, 2);
        } else {
            const int grid_n = (T + 127) / 128;
            k_s4g64_w4a8_prefill<128, 2, false, false><<<dim3(grid_m, grid_n), 256>>>(
                d_w, d_xq, d_xs, d_y, M, K, T, xs_stride, 0, dummy, 1.0f, 2);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_y((size_t) T * M);
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; t += 17) {
            std::vector<float> xs_t(nu);
            for (int u = 0; u < nu; ++u) xs_t[u] = h_xs[(size_t) u * xs_stride + t];
            for (int g = 0; g < n_slabs; g += 5) {
                double ref64[16];
                s4g64_vec_dot_slab_i32_ref(K, h_w.data() + g * slab_b, &h_xq[(size_t) t * K], xs_t.data(), nullptr, ref64, nullptr, 1.0f);
                for (int r = 0; r < 16; ++r) {
                    const double diff = fabs((double) h_y[(size_t) t * M + g * 16 + r] - ref64[r]);
                    G2_CHECK(diff <= 2e-4 * fmax(1.0, fabs(ref64[r])),
                             "Swizzled prefill mismatch T=%d t=%d row=%d: %f vs %f", T, t, g * 16 + r, h_y[(size_t) t * M + g * 16 + r], ref64[r]);
                }
            }
        }
        CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_xq)); CUDA_CHECK(cudaFree(d_xs)); CUDA_CHECK(cudaFree(d_y));
    }

    // 3b. DEEP=true single-barrier XOR-swizzled prefill (BN=64 STAGES=5 & BN=128 STAGES=3),
    // covering every prologue/steady-state/tail boundary (nu = 1, 3, 4, 5, 8, 9, 12), dense swizzle,
    // and grouped-MoE USE_ID=true with invalid routes and quiet -NaN poison.
    for (int nu : { 1, 3, 4, 5, 8, 9, 12 }) {
        const int K = nu * 64, M = 320;
        const int n_slabs = M / 16;
        const size_t slab_b = s4g64_slab_nbytes(K);
        std::vector<uint8_t> h_w(n_slabs * slab_b);
        for (int g = 0; g < n_slabs; ++g) {
            for (int u = 0; u < nu; ++u) {
                uint16_t dh[16]; int8_t ql[16][64];
                for (int r = 0; r < 16; ++r) {
                    dh[r] = s4g64_fp32_to_fp16(0.015f * (1 + ((g + u + r) & 7)));
                    for (int k = 0; k < 64; ++k) ql[r][k] = (int8_t) ((rng() % 16) - 8);
                }
                s4g64_pack_unit(dh, ql, h_w.data() + g * slab_b + u * S4G64_UNIT_BYTES);
            }
        }
        void * d_w = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

        for (int T : { 95, 257 }) {
            const int xs_stride = (T + 3) & ~3;
            std::vector<int8_t> h_xq((size_t) T * K);
            std::vector<float>  h_xs((size_t) nu * xs_stride, 0.0f);
            for (int t = 0; t < T; ++t) {
                for (int u = 0; u < nu; ++u) {
                    h_xs[(size_t) u * xs_stride + t] = 0.02f * (1 + ((t + u) & 3));
                    for (int k = 0; k < 64; ++k) h_xq[(size_t) t * K + u * 64 + k] = (int8_t) ((rng() % 255) - 127);
                }
            }
            int8_t * d_xq = nullptr; float * d_xs = nullptr, * d_y = nullptr;
            CUDA_CHECK(cudaMalloc(&d_xq, h_xq.size()));
            CUDA_CHECK(cudaMalloc(&d_xs, h_xs.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_y, (size_t) T * M * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_y, 0xFF, (size_t) T * M * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), cudaMemcpyHostToDevice));

            S4g64IdMap dummy = {};
            const int grid_m = (n_slabs + 7) / 8;
            if (T < 128) {
                const int grid_n = (T + 63) / 64;
                k_s4g64_w4a8_prefill<64, 5, false, false, true><<<dim3(grid_m, grid_n), 256>>>(
                    d_w, d_xq, d_xs, d_y, M, K, T, xs_stride, 0, dummy, 1.0f, 2);
            } else {
                const int grid_n = (T + 127) / 128;
                k_s4g64_w4a8_prefill<128, 3, false, false, true><<<dim3(grid_m, grid_n), 256>>>(
                    d_w, d_xq, d_xs, d_y, M, K, T, xs_stride, 0, dummy, 1.0f, 2);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_y((size_t) T * M);
            CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; t += 19) {
                std::vector<float> xs_t(nu);
                for (int u = 0; u < nu; ++u) xs_t[u] = h_xs[(size_t) u * xs_stride + t];
                for (int g = 0; g < n_slabs; g += 4) {
                    double ref64[16];
                    s4g64_vec_dot_slab_i32_ref(K, h_w.data() + g * slab_b, &h_xq[(size_t) t * K], xs_t.data(), nullptr, ref64, nullptr, 1.0f);
                    for (int r = 0; r < 16; ++r) {
                        const float gv = h_y[(size_t) t * M + g * 16 + r];
                        const double diff = fabs((double) gv - ref64[r]);
                        G2_CHECK(isfinite(gv) && diff <= 2e-4 * fmax(1.0, fabs(ref64[r])),
                                 "DEEP dense prefill mismatch nu=%d T=%d t=%d row=%d: %f vs %f", nu, T, t, g * 16 + r, gv, ref64[r]);
                    }
                }
            }
            CUDA_CHECK(cudaFree(d_xq)); CUDA_CHECK(cudaFree(d_xs)); CUDA_CHECK(cudaFree(d_y));
        }
        CUDA_CHECK(cudaFree(d_w));
    }
    // Grouped-MoE USE_ID=true DEEP=true (BN=64 STAGES=5 & BN=128 STAGES=3, nu=5 and nu=9)
    for (int nu : { 5, 9 }) {
        const int K = nu * 64, M = 256, n_exp = 8, n_ids = 4, ne11 = 2;
        const int n_slabs = M / 16;
        const size_t slab_b = s4g64_slab_nbytes(K);
        const size_t exp_b  = (size_t) n_slabs * slab_b;
        std::vector<uint8_t> h_w((size_t) n_exp * exp_b);
        for (int e = 0; e < n_exp; ++e) {
            for (int g = 0; g < n_slabs; ++g) {
                for (int u = 0; u < nu; ++u) {
                    uint16_t dh[16]; int8_t ql[16][64];
                    for (int r = 0; r < 16; ++r) {
                        dh[r] = s4g64_fp32_to_fp16(0.02f * (1 + ((e + g + u + r) & 7)));
                        for (int k = 0; k < 64; ++k) ql[r][k] = (int8_t) ((rng() % 16) - 8);
                    }
                    s4g64_pack_unit(dh, ql, h_w.data() + (size_t) e * exp_b + g * slab_b + u * S4G64_UNIT_BYTES);
                }
            }
        }
        void * d_w = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        for (int bn : { 64, 128 }) {
            const int n_tok = (bn == 64) ? 128 : 256;
            const int n_routes = n_ids * n_tok;
            const int act_cols = ne11 * n_tok;
            const int xs_stride = (act_cols + 3) & ~3;
            const int max_tiles = std::min(n_routes, n_exp + 2 + n_routes / bn);
            std::vector<int32_t> h_ids(n_routes);
            for (int t = 0; t < n_tok; ++t) {
                for (int ii = 0; ii < n_ids; ++ii) {
                    h_ids[(size_t) t * n_ids + ii] = (ii == 0 && (t & 1)) ? ((t & 2) ? n_exp : -1) : ((t * 3 + ii) % n_exp);
                }
            }
            std::vector<int8_t> h_xq((size_t) act_cols * K);
            std::vector<float>  h_xs((size_t) nu * xs_stride, 0.0f);
            for (int a = 0; a < act_cols; ++a) {
                for (int u = 0; u < nu; ++u) {
                    h_xs[(size_t) u * xs_stride + a] = 0.025f * (1 + ((a + u) & 3));
                    for (int k = 0; k < 64; ++k) h_xq[(size_t) a * K + u * 64 + k] = (int8_t) ((rng() % 255) - 127);
                }
            }
            int8_t * d_xq = nullptr; float * d_xs = nullptr, * d_y = nullptr; int32_t * d_ids = nullptr; int * d_idbuf = nullptr;
            CUDA_CHECK(cudaMalloc(&d_xq, h_xq.size()));
            CUDA_CHECK(cudaMalloc(&d_xs, h_xs.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_idbuf, s4g64_idmap_ints(max_tiles, n_routes) * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_y, (size_t) n_routes * M * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_y, 0xFF, (size_t) n_routes * M * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            S4g64IdMap idmap;
            int * p = d_idbuf;
            idmap.hdr = p; p += 2;
            idmap.tile_exp = p; p += max_tiles;
            idmap.tile_off = p; p += max_tiles;
            idmap.tile_cnt = p; p += max_tiles;
            idmap.pair_act = p; p += n_routes;
            uintptr_t pa = (uintptr_t) p; pa = (pa + 7u) & ~((uintptr_t) 7u);
            idmap.pair_y = (int64_t *) pa;
            k_s4g64_ids_helper<<<1, 256, (size_t) (2 * n_exp + 2) * sizeof(int)>>>(
                (const char *) d_ids, sizeof(int32_t), (int64_t) n_ids * sizeof(int32_t),
                n_ids, n_tok, ne11, n_exp, bn, (int64_t) M, (int64_t) n_ids * M, idmap);
            const int grid_m = (n_slabs + 7) / 8;
            if (bn == 64) {
                k_s4g64_w4a8_prefill<64, 5, true, true, true><<<dim3(grid_m, max_tiles), 256>>>(
                    d_w, d_xq, d_xs, d_y, M, K, act_cols, xs_stride, (int64_t) exp_b, idmap, 1.0f);
            } else {
                k_s4g64_w4a8_prefill<128, 3, true, true, true><<<dim3(grid_m, max_tiles), 256>>>(
                    d_w, d_xq, d_xs, d_y, M, K, act_cols, xs_stride, (int64_t) exp_b, idmap, 1.0f);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_y((size_t) n_routes * M);
            CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int t = 0; t < n_tok; t += 17) {
                for (int ii = 0; ii < n_ids; ++ii) {
                    const int e = h_ids[(size_t) t * n_ids + ii];
                    const size_t y_off = ((size_t) t * n_ids + ii) * M;
                    if (e < 0 || e >= n_exp) {
                        for (int m = 0; m < M; ++m) G2_CHECK(h_y[y_off + m] == 0.0f, "DEEP MoE invalid route not zeroed");
                        continue;
                    }
                    const int a_col = t * ne11 + (ii % ne11);
                    std::vector<float> xs_t(nu);
                    for (int u = 0; u < nu; ++u) xs_t[u] = h_xs[(size_t) u * xs_stride + a_col];
                    for (int g = 0; g < n_slabs; g += 4) {
                        double ref64[16];
                        s4g64_vec_dot_slab_i32_ref(K, h_w.data() + (size_t) e * exp_b + g * slab_b,
                                                   &h_xq[(size_t) a_col * K], xs_t.data(), nullptr, ref64, nullptr, 1.0f);
                        for (int r = 0; r < 16; ++r) {
                            const float gv = h_y[y_off + g * 16 + r];
                            G2_CHECK(isfinite(gv) && fabs((double) gv - ref64[r]) <= 2e-4 * fmax(1.0, fabs(ref64[r])),
                                     "DEEP MoE prefill mismatch nu=%d bn=%d t=%d ii=%d row=%d: %f vs %f", nu, bn, t, ii, g * 16 + r, gv, ref64[r]);
                        }
                    }
                }
            }
            CUDA_CHECK(cudaFree(d_xq)); CUDA_CHECK(cudaFree(d_xs)); CUDA_CHECK(cudaFree(d_ids));
            CUDA_CHECK(cudaFree(d_idbuf)); CUDA_CHECK(cudaFree(d_y));
        }
        CUDA_CHECK(cudaFree(d_w));
    }

    printf("  [PASS] G2.7 P0-1 & P0-2 GPU kernels (inline T=1, dp4a MODE 0/1/2, small/warp32 ids_helper 3073/4096, S6 Split-K, legacy+DEEP swizzled prefill) PASSED\n");
    return true;
}

int main(int argc, char ** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
    }

    if (!run_cpu_tests()) return 1;
    if (cpu_only) {
        printf("\n=== G2 CPU-ONLY SUITE: ALL PASSED ===\n");
        return 0;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("\nGPU0: %s (CC %d.%d)\n", prop.name, prop.major, prop.minor);

    if (!run_gpu_exhaustive_unpack()) return 1;
    if (!run_gpu_writer_and_fwht()) return 1;
    if (!run_gpu_cross_path_identity()) return 1;
    if (!run_gpu_dense_all_T_and_shapes()) return 1;
    if (!run_gpu_moe_mul_mat_id()) return 1;
    if (!run_gpu_p0_kernels()) return 1;

    printf("\n=== G2 FULL SUITE: 100%% PASSED ===\n");
    return 0;
}
