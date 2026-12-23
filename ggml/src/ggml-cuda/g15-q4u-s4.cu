#include "g15-q4u-s4.cuh"
#include "cp-async.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

static constexpr int Q4U_WARP   = 32;
static constexpr int Q4U_NWARPS = 4;

struct q4u_entry {
    const void *          base     = nullptr;
    size_t                bytes    = 0;
    ggml_backend_buffer_t buffer   = nullptr;
    int                   device   = -1;
    int                   n_rows   = 0;
    int                   n_cols   = 0;
    bool                  packed   = false;
    bool                  rejected = false;
};

static std::mutex                                  g_q4u_mu;
static std::unordered_map<const void *, q4u_entry> g_q4u_map;
static std::atomic<bool>                           g_q4u_any_packed{false};
static std::atomic<uint64_t>                       g_q4u_packed_count{0};
static std::atomic<uint64_t>                       g_q4u_rejected_count{0};
static std::atomic<uint64_t>                       g_q4u_bytes_saved{0};

static int q4u_env_int(const char * name, int defval) {
    const char * e = getenv(name);
    return (e && *e) ? atoi(e) : defval;
}

static __device__ __forceinline__ void q4u_mma_s4_s4(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) d; (void) a; (void) b0; (void) b1;
#endif
}

static __device__ __forceinline__ void q4u_mma_s4_u4(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) d; (void) a; (void) b0; (void) b1;
#endif
}

static __device__ __forceinline__ void q4u_unpack_scales(const uint8_t * sc, uint8_t & s0, uint8_t & m0, int & uniform) {
    uint8_t s[8], m[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s[j] = sc[j] & 63u;
        m[j] = sc[j + 4] & 63u;
    }
#pragma unroll
    for (int j = 4; j < 8; ++j) {
        s[j] = (sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4);
        m[j] = (sc[j + 4] >> 4)    | ((sc[j] >> 6) << 4);
    }
    s0 = s[0];
    m0 = m[0];
    int ok = 1;
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        ok &= (s[j] == s0) & (m[j] == m0);
    }
    uniform = ok;
}

static __global__ void k_q4u_check_uniform(const block_q4_K * blocks, int64_t n_blocks, int * bad_flag) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    int local_bad = 0;
    for (int64_t i = idx; i < n_blocks; i += stride) {
        uint8_t s0, m0;
        int ok;
        q4u_unpack_scales(blocks[i].scales, s0, m0, ok);
        if (!ok) {
            local_bad = 1;
            break;
        }
    }
    if (local_bad) {
        atomicOr(bad_flag, 1);
    }
}

static __device__ __forceinline__ uint32_t q4u_pack8_s4_from_q4k(const uint8_t * qs, int kc, int off_in_64) {
    const int hi = off_in_64 >= 32;
    const uint8_t * p = qs + 32 * kc + (off_in_64 & 31);
    uint32_t out = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t q = hi ? (uint32_t(p[i]) >> 4) : (uint32_t(p[i]) & 0x0Fu);
        out |= ((q ^ 8u) & 0x0Fu) << (4 * i);
    }
    return out;
}

static __global__ void k_q4u_pack_tiles(const block_q4_K * src, uint8_t * dst, int n_rows, int n_units) {
    const int rt   = blockIdx.y;
    const int iu   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int kc   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int row0 = rt * G15_Q4U_TILE_ROWS;
    GGML_UNUSED(n_rows);

    uint8_t * tile = dst + ((int64_t) rt * n_units + iu) * G15_Q4U_TILE_BYTES;

    const block_q4_K * b0 = src + (int64_t) (row0 + g) * n_units + iu;
    const block_q4_K * b1 = src + (int64_t) (row0 + g + 8) * n_units + iu;

    uint4 packed;
    packed.x = q4u_pack8_s4_from_q4k(b0->qs, kc, 8 * t);
    packed.y = q4u_pack8_s4_from_q4k(b1->qs, kc, 8 * t);
    packed.z = q4u_pack8_s4_from_q4k(b0->qs, kc, 32 + 8 * t);
    packed.w = q4u_pack8_s4_from_q4k(b1->qs, kc, 32 + 8 * t);
    *((uint4 *) (tile + kc * 512 + lane * 16)) = packed;

    if (tid < G15_Q4U_TILE_ROWS) {
        const block_q4_K * br = src + (int64_t) (row0 + tid) * n_units + iu;
        uint8_t s0, m0;
        int ok;
        q4u_unpack_scales(br->scales, s0, m0, ok);
        const float2 dm = __half22float2(br->dm);
        const half2 dm_eff = __float22half2_rn(make_float2(dm.x * float(s0), dm.y));
        ((half2 *) (tile + G15_Q4U_DM_OFFSET))[tid] = dm_eff;
        tile[G15_Q4U_M_OFFSET + tid] = m0;
    }
}

template <int P>
static __global__ void k_q4u_quant_act(
        const float * __restrict__ x, uint2 * __restrict__ b_frag,
        float * __restrict__ x_scale, float * __restrict__ x_sum,
        int n_units, int t_cols, int x_ld) {
    const int iu  = blockIdx.x;
    const int col = blockIdx.y;
    const int cg  = col >> 3;
    const int g   = col & 7;
    const int tid = threadIdx.x;

    constexpr float QMAX  = (P == 4) ? 32767.0f : 2047.0f;
    constexpr int   IQMAX = (P == 4) ? 32767 : 2047;

    const float xi = (col < t_cols) ? x[(int64_t) col * x_ld + iu * 256 + tid] : 0.0f;
    float amax = fabsf(xi);

    __shared__ float s_red[8];
    __shared__ int   s_q[256];

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = amax;
    }
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_red[tid] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        }
        if (tid == 0) {
            s_red[0] = v;
        }
    }
    __syncthreads();
    amax = s_red[0];

    const float scale = (amax > 0.0f) ? (amax / QMAX) : 0.0f;
    const float inv_s = (amax > 0.0f) ? (QMAX / amax) : 0.0f;
    int qi = (amax > 0.0f) ? __float2int_rn(xi * inv_s) : 0;
    qi = max(-IQMAX, min(IQMAX, qi));
    s_q[tid] = qi;

    int qsum = qi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
    }
    __syncthreads();
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = float(qsum);
    }
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_red[tid] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (tid == 0) {
            const int64_t meta_idx = ((int64_t) cg * n_units + iu) * 8 + g;
            x_scale[meta_idx] = scale;
            x_sum[meta_idx]   = v;
        }
    }

    if (tid < 16) {
        const int kc = tid >> 2;
        const int t  = tid & 3;
        const int lane = 4 * g + t;
        int v0[8], v1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v0[i] = s_q[64 * kc + 8 * t + i];
            v1[i] = s_q[64 * kc + 32 + 8 * t + i];
        }
        const int64_t base = (((int64_t) cg * n_units + iu) * 4 + kc) * P * 32;
#pragma unroll
        for (int p = 0; p < P; ++p) {
            const int sh = 4 * p;
            uint32_t b0 = 0, b1 = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                b0 |= (uint32_t(v0[i] >> sh) & 0x0Fu) << (4 * i);
                b1 |= (uint32_t(v1[i] >> sh) & 0x0Fu) << (4 * i);
            }
            b_frag[base + p * 32 + lane] = make_uint2(b0, b1);
        }
    }
}

template <int P, int NCG>
static __device__ __forceinline__ void q4u_accum_tile(
        const uint8_t * tile, const uint2 * b_base, const float * xs_base, const float * xm_base,
        int iu, int n_units, int lane, float (&acc)[NCG][4]) {
    const int g = lane >> 2;
    const int t = lane & 3;

    const half2 * dm_ptr = (const half2 *) (tile + G15_Q4U_DM_OFFSET);
    const uint8_t * m_ptr = tile + G15_Q4U_M_OFFSET;
    const float2 dm0 = __half22float2(dm_ptr[g]);
    const float2 dm1 = __half22float2(dm_ptr[g + 8]);
    const float z0 = 8.0f * dm0.x - dm0.y * float(m_ptr[g]);
    const float z1 = 8.0f * dm1.x - dm1.y * float(m_ptr[g + 8]);

    int c[NCG][P][4] = {{{0}}};
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
        const uint4 aq = __ldg((const uint4 *) (tile + kc * 512 + lane * 16));
        const uint32_t a[4] = {aq.x, aq.y, aq.z, aq.w};
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
            const uint2 * bp = b_base + (((int64_t) cg * n_units + iu) * 4 + kc) * P * 32 + lane;
#pragma unroll
            for (int p = 0; p < P - 1; ++p) {
                const uint2 bf = __ldg(bp + p * 32);
                q4u_mma_s4_u4(c[cg][p], a, bf.x, bf.y);
            }
            const uint2 bf_hi = __ldg(bp + (P - 1) * 32);
            q4u_mma_s4_s4(c[cg][P - 1], a, bf_hi.x, bf_hi.y);
        }
    }

#pragma unroll
    for (int cg = 0; cg < NCG; ++cg) {
        const int64_t mi0 = ((int64_t) cg * n_units + iu) * 8 + 2 * t;
        const float xs0 = __ldg(xs_base + mi0), xs1 = __ldg(xs_base + mi0 + 1);
        const float xm0 = __ldg(xm_base + mi0), xm1 = __ldg(xm_base + mi0 + 1);
        int ct0, ct1, ct2, ct3;
        if constexpr (P == 3) {
            ct0 = (((c[cg][2][0] << 4) + c[cg][1][0]) << 4) + c[cg][0][0];
            ct1 = (((c[cg][2][1] << 4) + c[cg][1][1]) << 4) + c[cg][0][1];
            ct2 = (((c[cg][2][2] << 4) + c[cg][1][2]) << 4) + c[cg][0][2];
            ct3 = (((c[cg][2][3] << 4) + c[cg][1][3]) << 4) + c[cg][0][3];
        } else {
            ct0 = (((((c[cg][3][0] << 4) + c[cg][2][0]) << 4) + c[cg][1][0]) << 4) + c[cg][0][0];
            ct1 = (((((c[cg][3][1] << 4) + c[cg][2][1]) << 4) + c[cg][1][1]) << 4) + c[cg][0][1];
            ct2 = (((((c[cg][3][2] << 4) + c[cg][2][2]) << 4) + c[cg][1][2]) << 4) + c[cg][0][2];
            ct3 = (((((c[cg][3][3] << 4) + c[cg][2][3]) << 4) + c[cg][1][3]) << 4) + c[cg][0][3];
        }
        acc[cg][0] += xs0 * (float(ct0) * dm0.x + xm0 * z0);
        acc[cg][1] += xs1 * (float(ct1) * dm0.x + xm1 * z0);
        acc[cg][2] += xs0 * (float(ct2) * dm1.x + xm0 * z1);
        acc[cg][3] += xs1 * (float(ct3) * dm1.x + xm1 * z1);
    }
}

// Direct LDG.128 streaming verify/decode kernel (T <= 16).
template <int P, int NCG, int NW = Q4U_NWARPS>
__launch_bounds__(NW * Q4U_WARP, (NCG == 1) ? 4 : 2)
static __global__ void k_q4u_gemm_s4(
        const uint8_t * __restrict__ w_q4u,
        const uint2   * __restrict__ b_frag,
        const float   * __restrict__ x_scale,
        const float   * __restrict__ x_sum,
        float         * __restrict__ y,
        int n_rows, int n_units, int t_cols, int y_ld, int col_offset) {
    const int rt   = blockIdx.x;
    const int cg0  = blockIdx.y * NCG;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const uint8_t * row_tiles = w_q4u + (int64_t) rt * n_units * G15_Q4U_TILE_BYTES;
    const uint2 * b_base = b_frag + (int64_t) cg0 * n_units * 4 * P * 32;
    const float * xs_base = x_scale + (int64_t) cg0 * n_units * 8;
    const float * xm_base = x_sum   + (int64_t) cg0 * n_units * 8;

    float acc[NCG][4] = {{0}};
    for (int iu = warp; iu < n_units; iu += NW) {
        const uint8_t * tile = row_tiles + (int64_t) iu * G15_Q4U_TILE_BYTES;
        q4u_accum_tile<P, NCG>(tile, b_base, xs_base, xm_base, iu, n_units, lane, acc);
    }

    __shared__ float s_out[NW - 1][NCG * 4 * Q4U_WARP];
    if (warp > 0) {
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                s_out[warp - 1][(cg * 4 + l) * Q4U_WARP + lane] = acc[cg][l];
            }
        }
    }
    __syncthreads();
    if (warp != 0) {
        return;
    }
#pragma unroll
    for (int w = 0; w < NW - 1; ++w) {
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                acc[cg][l] += s_out[w][(cg * 4 + l) * Q4U_WARP + lane];
            }
        }
    }

    const int r0 = rt * G15_Q4U_TILE_ROWS + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int cg = 0; cg < NCG; ++cg) {
        const int c0 = col_offset + (cg0 + cg) * 8 + 2 * t;
        const int c1 = c0 + 1;
        if (r0 < n_rows) {
            if (c0 < t_cols) y[(int64_t) c0 * y_ld + r0] = acc[cg][0];
            if (c1 < t_cols) y[(int64_t) c1 * y_ld + r0] = acc[cg][1];
        }
        if (r1 < n_rows) {
            if (c0 < t_cols) y[(int64_t) c0 * y_ld + r1] = acc[cg][2];
            if (c1 < t_cols) y[(int64_t) c1 * y_ld + r1] = acc[cg][3];
        }
    }
}

// Prefill / wide-batch kernel (caches weight A fragments across up to 8 col-groups = 64 tokens per CTA).
template <int P, int NW = Q4U_NWARPS>
static __global__ void k_q4u_gemm_s4_pf(
        const uint8_t * __restrict__ w_q4u,
        const uint2   * __restrict__ b_frag,
        const float   * __restrict__ x_scale,
        const float   * __restrict__ x_sum,
        float         * __restrict__ y,
        int n_rows, int n_units, int t_cols, int y_ld, int col_offset, int ncg_total) {
    const int rt   = blockIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const uint8_t * row_tiles = w_q4u + (int64_t) rt * n_units * G15_Q4U_TILE_BYTES;

    float acc[8][4] = {{0}};
    for (int iu = warp; iu < n_units; iu += NW) {
        const uint8_t * tile = row_tiles + (int64_t) iu * G15_Q4U_TILE_BYTES;
        const half2 * dm_ptr = (const half2 *) (tile + G15_Q4U_DM_OFFSET);
        const uint8_t * m_ptr = tile + G15_Q4U_M_OFFSET;
        const float2 dm0 = __half22float2(dm_ptr[g]);
        const float2 dm1 = __half22float2(dm_ptr[g + 8]);
        const float z0 = 8.0f * dm0.x - dm0.y * float(m_ptr[g]);
        const float z1 = 8.0f * dm1.x - dm1.y * float(m_ptr[g + 8]);

        uint4 aq[4];
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            aq[kc] = __ldg((const uint4 *) (tile + kc * 512 + lane * 16));
        }
        for (int cg = 0; cg < ncg_total; ++cg) {
            const uint2 * b_cg = b_frag + ((int64_t) cg * n_units + iu) * 4 * P * 32 + lane;
            int c[P][4] = {{0}};
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                const uint32_t a[4] = {aq[kc].x, aq[kc].y, aq[kc].z, aq[kc].w};
                const uint2 * bp = b_cg + kc * P * 32;
#pragma unroll
                for (int p = 0; p < P - 1; ++p) {
                    const uint2 bv = __ldg(bp + p * 32);
                    q4u_mma_s4_u4(c[p], a, bv.x, bv.y);
                }
                const uint2 bvh = __ldg(bp + (P - 1) * 32);
                q4u_mma_s4_s4(c[P - 1], a, bvh.x, bvh.y);
            }
            const int64_t mi0 = ((int64_t) cg * n_units + iu) * 8 + 2 * t;
            const float xs0 = __ldg(x_scale + mi0), xs1 = __ldg(x_scale + mi0 + 1);
            const float xm0 = __ldg(x_sum   + mi0), xm1 = __ldg(x_sum   + mi0 + 1);
            int ct0, ct1, ct2, ct3;
            if constexpr (P == 3) {
                ct0 = (((c[2][0] << 4) + c[1][0]) << 4) + c[0][0];
                ct1 = (((c[2][1] << 4) + c[1][1]) << 4) + c[0][1];
                ct2 = (((c[2][2] << 4) + c[1][2]) << 4) + c[0][2];
                ct3 = (((c[2][3] << 4) + c[1][3]) << 4) + c[0][3];
            } else {
                ct0 = (((((c[3][0] << 4) + c[2][0]) << 4) + c[1][0]) << 4) + c[0][0];
                ct1 = (((((c[3][1] << 4) + c[2][1]) << 4) + c[1][1]) << 4) + c[0][1];
                ct2 = (((((c[3][2] << 4) + c[2][2]) << 4) + c[1][2]) << 4) + c[0][2];
                ct3 = (((((c[3][3] << 4) + c[2][3]) << 4) + c[1][3]) << 4) + c[0][3];
            }
            acc[cg][0] += xs0 * (float(ct0) * dm0.x + xm0 * z0);
            acc[cg][1] += xs1 * (float(ct1) * dm0.x + xm1 * z0);
            acc[cg][2] += xs0 * (float(ct2) * dm1.x + xm0 * z1);
            acc[cg][3] += xs1 * (float(ct3) * dm1.x + xm1 * z1);
        }
    }
    __shared__ float s_out[NW - 1][8 * 4 * Q4U_WARP];
    if (warp > 0) {
        for (int cg = 0; cg < ncg_total; ++cg) {
            for (int l = 0; l < 4; ++l) {
                s_out[warp - 1][(cg * 4 + l) * Q4U_WARP + lane] = acc[cg][l];
            }
        }
    }
    __syncthreads();
    if (warp != 0) {
        return;
    }
    for (int w = 0; w < NW - 1; ++w) {
        for (int cg = 0; cg < ncg_total; ++cg) {
            for (int l = 0; l < 4; ++l) {
                acc[cg][l] += s_out[w][(cg * 4 + l) * Q4U_WARP + lane];
            }
        }
    }
    const int r0 = rt * G15_Q4U_TILE_ROWS + g;
    const int r1 = r0 + 8;
    for (int cg = 0; cg < ncg_total; ++cg) {
        const int c0 = col_offset + cg * 8 + 2 * t;
        const int c1 = c0 + 1;
        if (r0 < n_rows) {
            if (c0 < t_cols) y[(int64_t) c0 * y_ld + r0] = acc[cg][0];
            if (c1 < t_cols) y[(int64_t) c1 * y_ld + r0] = acc[cg][1];
        }
        if (r1 < n_rows) {
            if (c0 < t_cols) y[(int64_t) c0 * y_ld + r1] = acc[cg][2];
            if (c1 < t_cols) y[(int64_t) c1 * y_ld + r1] = acc[cg][3];
        }
    }
}

static size_t q4u_scratch_bytes_inner(int n_cols, int t_chunk, int planes) {
    const int n_units = n_cols / G15_Q4U_GROUP_K;
    const int ncg = (t_chunk + 7) / 8;
    const size_t b_bytes = (size_t) ncg * n_units * 4 * planes * 32 * sizeof(uint2);
    const size_t s_bytes = (size_t) ncg * n_units * 8 * sizeof(float);
    return ((b_bytes + 255) & ~size_t(255)) + 2 * ((s_bytes + 255) & ~size_t(255));
}

} // namespace

bool g15_q4u_s4_enabled() {
    static const bool on = q4u_env_int("LLAMA_G15_Q4U_S4", 0) != 0;
    return on;
}

int g15_q4u_s4_planes() {
    static const int p = (q4u_env_int("LLAMA_G15_Q4U_S4_PLANES", 3) == 4) ? 4 : 3;
    return p;
}

bool g15_q4u_s4_active() {
    return g_q4u_any_packed.load(std::memory_order_acquire);
}

bool g15_q4u_s4_touches(const ggml_tensor * t) {
    if (!g15_q4u_s4_active() || t == nullptr) {
        return false;
    }
    const char * p = (const char *) t->data;
    const size_t n = ggml_nbytes(t);
    std::lock_guard<std::mutex> lk(g_q4u_mu);
    for (const auto & kv : g_q4u_map) {
        const auto & e = kv.second;
        if (!e.packed) continue;
        const char * b = (const char *) e.base;
        if (p < b + e.bytes && p + n > b) {
            return true;
        }
    }
    return false;
}

void g15_q4u_s4_on_buffer_clear(ggml_backend_buffer_t buffer) {
    if (!g15_q4u_s4_active()) return;
    std::lock_guard<std::mutex> lk(g_q4u_mu);
    for (auto it = g_q4u_map.begin(); it != g_q4u_map.end(); ) {
        if (it->second.buffer == buffer) {
            it = g_q4u_map.erase(it);
        } else {
            ++it;
        }
    }
    g_q4u_any_packed.store(!g_q4u_map.empty(), std::memory_order_release);
}

void g15_q4u_s4_on_buffer_free(ggml_backend_buffer_t buffer) {
    g15_q4u_s4_on_buffer_clear(buffer);
}

size_t g15_q4u_s4_act_scratch_bytes(int n_cols, int t_cols, int planes) {
    return q4u_scratch_bytes_inner(n_cols, std::min(t_cols, 64), planes);
}

int g15_q4u_s4_check_and_pack_raw(const void * src_q4k, void * dst_q4u,
                                  int n_rows, int n_cols, cudaStream_t stream) {
    if (n_rows <= 0 || n_cols <= 0 || (n_rows % G15_Q4U_TILE_ROWS) != 0 || (n_cols % G15_Q4U_GROUP_K) != 0) {
        return -1;
    }
    const int n_units = n_cols / G15_Q4U_GROUP_K;
    const int64_t n_blocks = (int64_t) n_rows * n_units;

    int * d_bad = nullptr;
    if (cudaMalloc(&d_bad, sizeof(int)) != cudaSuccess) return -2;
    CUDA_CHECK(cudaMemsetAsync(d_bad, 0, sizeof(int), stream));
    const int grid_chk = (int) std::min<int64_t>((n_blocks + 255) / 256, 4096);
    k_q4u_check_uniform<<<grid_chk, 256, 0, stream>>>((const block_q4_K *) src_q4k, n_blocks, d_bad);
    int h_bad = 0;
    CUDA_CHECK(cudaMemcpyAsync(&h_bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(d_bad));
    if (h_bad != 0) {
        return 1;
    }

    const dim3 grid_pk(n_units, n_rows / G15_Q4U_TILE_ROWS);
    k_q4u_pack_tiles<<<grid_pk, 128, 0, stream>>>((const block_q4_K *) src_q4k, (uint8_t *) dst_q4u, n_rows, n_units);
    CUDA_CHECK(cudaGetLastError());
    return 0;
}

void g15_q4u_s4_gemm_raw(const void * w_q4u, const float * x_f32, float * y_f32,
                         int n_rows, int n_cols, int t_cols, int x_ld, int y_ld,
                         int planes, int mode, void * act_scratch, size_t act_scratch_bytes,
                         cudaStream_t stream) {
    GGML_UNUSED(mode);
    const int n_units = n_cols / G15_Q4U_GROUP_K;
    const int chunk_max = (t_cols > 16) ? 64 : 16;
    for (int col0 = 0; col0 < t_cols; col0 += chunk_max) {
        const int tc = std::min(chunk_max, t_cols - col0);
        const int ncg = (tc + 7) / 8;
        const size_t need = q4u_scratch_bytes_inner(n_cols, tc, planes);
        GGML_ASSERT(act_scratch_bytes >= need);

        char * ptr = (char *) act_scratch;
        const size_t b_bytes = ((size_t) ncg * n_units * 4 * planes * 32 * sizeof(uint2) + 255) & ~size_t(255);
        const size_t s_bytes = ((size_t) ncg * n_units * 8 * sizeof(float) + 255) & ~size_t(255);
        uint2 * b_frag  = (uint2 *) ptr;
        float * x_scale = (float *) (ptr + b_bytes);
        float * x_sum   = (float *) (ptr + b_bytes + s_bytes);

        const dim3 qgrid(n_units, ncg * 8);
        const dim3 bdim(Q4U_WARP, Q4U_NWARPS);
        const dim3 gdim(n_rows / G15_Q4U_TILE_ROWS, 1);

        if (planes == 4) {
            k_q4u_quant_act<4><<<qgrid, 256, 0, stream>>>(x_f32 + (int64_t) col0 * x_ld, b_frag, x_scale, x_sum, n_units, tc, x_ld);
            if (ncg == 1)      k_q4u_gemm_s4<4, 1><<<gdim, bdim, 0, stream>>>((const uint8_t *) w_q4u, b_frag, x_scale, x_sum, y_f32, n_rows, n_units, t_cols, y_ld, col0);
            else if (ncg == 2) k_q4u_gemm_s4<4, 2><<<gdim, bdim, 0, stream>>>((const uint8_t *) w_q4u, b_frag, x_scale, x_sum, y_f32, n_rows, n_units, t_cols, y_ld, col0);
            else               k_q4u_gemm_s4_pf<4><<<gdim, bdim, 0, stream>>>((const uint8_t *) w_q4u, b_frag, x_scale, x_sum, y_f32, n_rows, n_units, t_cols, y_ld, col0, ncg);
        } else {
            k_q4u_quant_act<3><<<qgrid, 256, 0, stream>>>(x_f32 + (int64_t) col0 * x_ld, b_frag, x_scale, x_sum, n_units, tc, x_ld);
            if (ncg == 1)      k_q4u_gemm_s4<3, 1><<<gdim, bdim, 0, stream>>>((const uint8_t *) w_q4u, b_frag, x_scale, x_sum, y_f32, n_rows, n_units, t_cols, y_ld, col0);
            else if (ncg == 2) k_q4u_gemm_s4<3, 2><<<gdim, bdim, 0, stream>>>((const uint8_t *) w_q4u, b_frag, x_scale, x_sum, y_f32, n_rows, n_units, t_cols, y_ld, col0);
            else               k_q4u_gemm_s4_pf<3><<<gdim, bdim, 0, stream>>>((const uint8_t *) w_q4u, b_frag, x_scale, x_sum, y_f32, n_rows, n_units, t_cols, y_ld, col0, ncg);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

bool g15_q4u_s4_try_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                            const ggml_tensor * src1, ggml_tensor * dst) {
    if (!g15_q4u_s4_enabled()) {
        return false;
    }
    static const bool skip_head = q4u_env_int("LLAMA_G15_Q4U_S4_SKIP_HEAD", 0) != 0;
    if (src0->type != GGML_TYPE_Q4_K || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE || cc >= GGML_CUDA_CC_HOPPER) {
        return false;
    }
    if (src0->view_src != nullptr || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src1->ne[2] != 1 || src1->ne[3] != 1 ||
            (src0->ne[0] % G15_Q4U_GROUP_K) != 0 || (src0->ne[1] % G15_Q4U_TILE_ROWS) != 0) {
        return false;
    }
    const int n_units = (int) (src0->ne[0] / G15_Q4U_GROUP_K);
    if (src0->nb[0] != sizeof(block_q4_K) || src0->nb[1] != (size_t) n_units * sizeof(block_q4_K) ||
            src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (!src0->buffer || ggml_backend_buffer_get_type(src0->buffer) != ggml_backend_cuda_buffer_type(ctx.device) ||
            ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    if (src0->name[0] != '\0' && strcmp(src0->name, "token_embd.weight") == 0) {
        return false;
    }
    if (skip_head && src0->name[0] != '\0' && strcmp(src0->name, "output.weight") == 0) {
        return false;
    }

    q4u_entry entry;
    bool known = false;
    {
        std::lock_guard<std::mutex> lk(g_q4u_mu);
        auto it = g_q4u_map.find(src0->data);
        if (it != g_q4u_map.end()) {
            entry = it->second;
            known = true;
        }
    }
    if (known && (entry.rejected || entry.device != ctx.device)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    if (!known) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &st));
        if (st != cudaStreamCaptureStatusNone) {
            return false;
        }
        const int n_rows = (int) src0->ne[1];
        const int n_cols = (int) src0->ne[0];
        const size_t packed_bytes = (size_t) n_rows * n_units * G15_Q4U_BLK_BYTES;
        void * tmp = nullptr;
        if (cudaMalloc(&tmp, packed_bytes) != cudaSuccess) {
            std::lock_guard<std::mutex> lk(g_q4u_mu);
            g_q4u_map[src0->data] = q4u_entry{src0->data, (size_t) n_rows * n_units * sizeof(block_q4_K), src0->buffer, ctx.device, n_rows, n_cols, false, true};
            return false;
        }
        const int rc = g15_q4u_s4_check_and_pack_raw(src0->data, tmp, n_rows, n_cols, stream);
        if (rc != 0) {
            CUDA_CHECK(cudaFree(tmp));
            std::lock_guard<std::mutex> lk(g_q4u_mu);
            g_q4u_map[src0->data] = q4u_entry{src0->data, (size_t) n_rows * n_units * sizeof(block_q4_K), src0->buffer, ctx.device, n_rows, n_cols, false, true};
            g_q4u_rejected_count.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(src0->data, tmp, packed_bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(tmp));

        entry = q4u_entry{src0->data, (size_t) n_rows * n_units * sizeof(block_q4_K), src0->buffer, ctx.device, n_rows, n_cols, true, false};
        {
            std::lock_guard<std::mutex> lk(g_q4u_mu);
            g_q4u_map[src0->data] = entry;
        }
        g_q4u_any_packed.store(true, std::memory_order_release);
        const uint64_t cnt = g_q4u_packed_count.fetch_add(1, std::memory_order_relaxed) + 1;
        const uint64_t saved = g_q4u_bytes_saved.fetch_add((uint64_t) n_rows * n_units * 11u, std::memory_order_relaxed) + (uint64_t) n_rows * n_units * 11u;
        if (cnt == 1 || cnt == 417 || cnt % 100 == 0) {
            GGML_LOG_INFO("g15-q4u-s4: ENGAGED (LLAMA_G15_Q4U_S4=1, planes=%d), packed %llu tensors, logical read reduction %.1f MiB\n",
                    g15_q4u_s4_planes(), (unsigned long long) cnt, double(saved) / (1024.0 * 1024.0));
        }
    }

    const int planes = g15_q4u_s4_planes();
    const int t_cols = (int) src1->ne[1];
    const size_t scratch_b = g15_q4u_s4_act_scratch_bytes((int) src0->ne[0], t_cols, planes);
    ggml_cuda_pool_alloc<char> scratch(ctx.pool(), scratch_b);
    g15_q4u_s4_gemm_raw(src0->data, (const float *) src1->data, (float *) dst->data,
                        (int) src0->ne[1], (int) src0->ne[0], t_cols,
                        (int) (src1->nb[1] / sizeof(float)), (int) (dst->nb[1] / sizeof(float)),
                        planes, 0, scratch.get(), scratch_b, stream);
    return true;
}

#else

bool g15_q4u_s4_enabled() { return false; }
int  g15_q4u_s4_planes() { return 3; }
bool g15_q4u_s4_active() { return false; }
bool g15_q4u_s4_touches(const ggml_tensor *) { return false; }
void g15_q4u_s4_on_buffer_clear(ggml_backend_buffer_t) {}
void g15_q4u_s4_on_buffer_free(ggml_backend_buffer_t) {}
bool g15_q4u_s4_try_mul_mat(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }
int  g15_q4u_s4_check_and_pack_raw(const void *, void *, int, int, cudaStream_t) { return -1; }
void g15_q4u_s4_gemm_raw(const void *, const float *, float *, int, int, int, int, int, int, int, void *, size_t, cudaStream_t) {}
size_t g15_q4u_s4_act_scratch_bytes(int, int, int) { return 0; }

#endif
