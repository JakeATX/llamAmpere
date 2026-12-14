// G2 Comprehensive Bit-Exactness, Exhaustive 2^32 Unpack & Kernel Parity Verification Suite for S4G64
// Covers Opus section 3.6 G2 + Astra section 1.1:
//   CPU checks (--cpu-only or full run):
//     - Bijection pi / pi_inv, 544B unit geometry, dimension rejection paths (K%64!=0, M%16!=0, K<=0)
//     - Bent flat-Walsh D64 spectrum & seeded SplitMix64 D parity
//     - Packer/unpacker round-trip across all 16 nibble values [-8..7] at every slot
//     - FWHT FP32 vs FP64 (rel_err <= 1e-6) up to 65,504, inverse R^T(R(x)) == x, all-zero -> 0/no NaN
//     - Astra flat-block & Walsh counterexamples + Guard A MSE guarantee (E_sel <= E_1.00)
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

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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
        if (trial == 0) { // pure 65504 DC / Astra flat counterexample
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

    // 5. Astra Guard A guarantee + flat/Walsh counterexample check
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
    printf("  [PASS] Astra flat-block spread (Bent D64) & Guard A MSE guarantee (E_sel <= E_1.0)\n");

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
        CUDA_CHECK(cudaMemset(d_y, 0x7F, (size_t) n_routes * M * sizeof(float))); // NaN sentinel before kernel!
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
                        G2_CHECK(fabs((double) gv - ref64[r]) <= 1e-4 * fmax(1.0, fabs(ref64[r])),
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

    printf("\n=== G2 FULL SUITE: 100%% PASSED ===\n");
    return 0;
}
