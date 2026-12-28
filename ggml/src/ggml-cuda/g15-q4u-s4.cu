#include "g15-q4u-s4.cuh"
#include "g15-q4u-igemm.cuh"
#include "g15-u4v.cuh"
#include "cp-async.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "mmq.cuh"
#include "quantize.cuh"
#include "prefill-glue.cuh"
#include "pf-wave1-cache.cuh"
#endif

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

static constexpr int Q4U_WARP   = 32;
static constexpr int Q4U_NWARPS = 4;
static constexpr int Q4U_PF_CHUNK = 2048;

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

static bool q4u_pf_s8_enabled() {
    static const bool on = q4u_env_int("LLAMA_G15_Q4U_S4_PF_S8", 1) != 0;
    return on;
}

static bool q4u_pf_v7_enabled() {
    static const bool on = q4u_env_int("LLAMA_G15_Q4U_S4_PF_V7", 1) != 0;
    return on;
}

static int q4u_act_share_mode() {
    static const int m = q4u_env_int("LLAMA_G15_Q4U_S4_ACT_SHARE", 0);
    return m;
}

struct q4u_act_entry {
    const ggml_tensor * src1   = nullptr;
    const void *        data   = nullptr;
    uint64_t            epoch  = 0;
    cudaStream_t        stream = nullptr;
    int                 dev    = -1;
    int                 n_cols = 0;
    int                 t_cols = 0;
    int                 x_ld   = 0;
    int                 col0   = 0;
    int                 tc     = 0;
    int                 planes = 0;
    bool                pf_s8  = false;
    uint64_t            lru    = 0;
    char *              ptr    = nullptr;
    size_t              cap    = 0;
};

struct q4u_act_state {
    q4u_act_entry entries[4];
    uint64_t      tick = 0;
    std::vector<std::pair<char *, int>> retired;
};

static std::mutex                                                  g_q4u_act_mu;
static std::map<const ggml_backend_cuda_context *, q4u_act_state>  g_q4u_act_cache;
static std::atomic_flag                                            g_q4u_act_logged = ATOMIC_FLAG_INIT;

static char * q4u_act_share_get(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
        int n_cols, int t_cols, int x_ld, int col0, int tc, int planes, bool pf_s8,
        size_t need, bool & hit) {
    hit = false;
    if (ctx.scratch_borrowed || ctx.curr_stream_no != 0 || src1->data == nullptr) {
        return nullptr;
    }
    cudaStream_t stream = ctx.stream();
    std::lock_guard<std::mutex> lk(g_q4u_act_mu);
    q4u_act_state & st = g_q4u_act_cache[&ctx];
    for (auto & e : st.entries) {
        if (e.ptr != nullptr && e.epoch == ctx.graph_epoch && e.src1 == src1 && e.data == src1->data &&
                e.stream == stream && e.dev == ctx.device && e.n_cols == n_cols && e.t_cols == t_cols &&
                e.x_ld == x_ld && e.col0 == col0 && e.tc == tc && e.planes == planes && e.pf_s8 == pf_s8 &&
                e.cap >= need) {
            e.lru = ++st.tick;
            hit = true;
            return e.ptr;
        }
    }
    q4u_act_entry * v = &st.entries[0];
    for (auto & e : st.entries) {
        if (e.epoch != ctx.graph_epoch) {
            v = &e;
            break;
        }
        if (e.lru < v->lru) {
            v = &e;
        }
    }
    if (v->dev != ctx.device || v->cap < need) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        const size_t alloc = (need + 4095) & ~size_t(4095);
        char * np = nullptr;
        if (cudaMalloc((void **) &np, alloc) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        if (v->ptr != nullptr) {
            st.retired.push_back({ v->ptr, v->dev });
        }
        v->ptr = np;
        v->cap = alloc;
        v->dev = ctx.device;
    }
    v->src1   = src1;
    v->data   = src1->data;
    v->epoch  = ctx.graph_epoch;
    v->stream = stream;
    v->n_cols = n_cols;
    v->t_cols = t_cols;
    v->x_ld   = x_ld;
    v->col0   = col0;
    v->tc     = tc;
    v->planes = planes;
    v->pf_s8  = pf_s8;
    v->lru    = ++st.tick;
    return v->ptr;
}

static __device__ __forceinline__ void q4u_cp_async_4(void * smem_ptr, const void * glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t sa = (uint32_t) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sa), "l"(glob_ptr));
#else
    *(uint32_t *) smem_ptr = *(const uint32_t *) glob_ptr;
#endif
}

static __device__ __forceinline__ void q4u_cp_async_8(void * smem_ptr, const void * glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t sa = (uint32_t) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(sa), "l"(glob_ptr));
#else
    *(uint2 *) smem_ptr = *(const uint2 *) glob_ptr;
#endif
}

static __device__ __forceinline__ void q4u_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
}

template <int N>
static __device__ __forceinline__ void q4u_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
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

static __device__ __forceinline__ void q4u_mma_u8_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) d; (void) a; (void) b0; (void) b1;
#endif
}

// Convert 4 packed (q ^ 8) nibbles in bits [15:0] back to 4 unsigned u8 values (q in 0..15).
static __device__ __forceinline__ uint32_t q4u_s4x4_to_u8x4(uint32_t v16) {
    uint32_t b = (v16 & 0x000Fu)
               | ((v16 & 0x00F0u) << 4)
               | ((v16 & 0x0F00u) << 8)
               | ((v16 & 0xF000u) << 12);
    return b ^ 0x08080808u;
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
        ((half2  *) (tile + G15_Q4U_DM_OFFSET))[tid] = br->dm;
        ((uchar2 *) (tile + G15_Q4U_SM_OFFSET))[tid] = make_uchar2(s0, m0);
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

// Per-32 signed int8 activation quantizer matching m16n8k32.u8.s8 B-fragment layout.
static __global__ void k_q4u_quant_q8_32(
        const float * __restrict__ x, uint2 * __restrict__ b_q8,
        float * __restrict__ x_scale, float * __restrict__ x_sum,
        int n_k32, int ncg, int t_cols, int x_ld) {
    const int warp = threadIdx.x >> 5;
    const int t32  = threadIdx.x & 31;
    const int k32  = blockIdx.x * 4 + warp;
    if (k32 >= n_k32) return;

    const int col = blockIdx.y;
    const int cg  = col >> 3;
    const int g   = col & 7;

    const float xi = (col < t_cols) ? x[(int64_t) col * x_ld + k32 * 32 + t32] : 0.0f;
    float amax = fabsf(xi);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    int qi = (amax > 0.0f) ? __float2int_rn(xi * (127.0f / amax)) : 0;
    qi = max(-127, min(127, qi));

    int qsum = qi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
    }

    const int64_t mi = ((int64_t) k32 * ncg + cg) * 8 + g;
    if (t32 == 0) {
        x_scale[mi] = scale;
        x_sum[mi]   = float(qsum);
    }

    const int t = t32 & 3;
    uint32_t b0 = 0, b1 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v0 = __shfl_sync(0xffffffffu, qi, 4 * t + i);
        const int v1 = __shfl_sync(0xffffffffu, qi, 16 + 4 * t + i);
        b0 |= (uint32_t(v0) & 0xFFu) << (8 * i);
        b1 |= (uint32_t(v1) & 0xFFu) << (8 * i);
    }
    if (t32 < 4) {
        b_q8[((int64_t) k32 * ncg + cg) * 32 + (4 * g + t32)] = make_uint2(b0, b1);
    }
}

// Direct LDG.128 streaming verify/decode kernel (T <= 16) with NMT row-tile reuse.
template <int P, int NCG, int NW, int NMT>
__launch_bounds__(NW * Q4U_WARP, (NMT == 1 && NCG == 1) ? 4 : 2)
static __global__ void k_q4u_gemm_s4(
        const uint8_t * __restrict__ w_q4u,
        const uint2   * __restrict__ b_frag,
        const float   * __restrict__ x_scale,
        const float   * __restrict__ x_sum,
        float         * __restrict__ y,
        int n_rows, int n_units, int t_cols, int y_ld, int col_offset) {
    const int rt0  = blockIdx.x * NMT;
    const int n_rt = n_rows / G15_Q4U_TILE_ROWS;
    const int cg0  = blockIdx.y * NCG;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const uint2 * b_base = b_frag + (int64_t) cg0 * n_units * 4 * P * 32;
    const float * xs_base = x_scale + (int64_t) cg0 * n_units * 8;
    const float * xm_base = x_sum   + (int64_t) cg0 * n_units * 8;

    float acc[NMT][NCG][4] = {{{0}}};
    for (int iu = warp; iu < n_units; iu += NW) {
#pragma unroll
        for (int m = 0; m < NMT; ++m) {
            if (rt0 + m >= n_rt) break;
            const uint8_t * tile = w_q4u + ((int64_t) (rt0 + m) * n_units + iu) * G15_Q4U_TILE_BYTES;
            const half2  * dm_ptr = (const half2  *) (tile + G15_Q4U_DM_OFFSET);
            const uchar2 * sm_ptr = (const uchar2 *) (tile + G15_Q4U_SM_OFFSET);
            const float2 dm0 = __half22float2(dm_ptr[g]);
            const float2 dm1 = __half22float2(dm_ptr[g + 8]);
            const uchar2 sm0 = sm_ptr[g];
            const uchar2 sm1 = sm_ptr[g + 8];
            const float d0 = dm0.x * float(sm0.x);
            const float d1 = dm1.x * float(sm1.x);
            const float z0 = 8.0f * d0 - dm0.y * float(sm0.y);
            const float z1 = 8.0f * d1 - dm1.y * float(sm1.y);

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
                acc[m][cg][0] += xs0 * (float(ct0) * d0 + xm0 * z0);
                acc[m][cg][1] += xs1 * (float(ct1) * d0 + xm1 * z0);
                acc[m][cg][2] += xs0 * (float(ct2) * d1 + xm0 * z1);
                acc[m][cg][3] += xs1 * (float(ct3) * d1 + xm1 * z1);
            }
        }
    }

    if constexpr (NW > 1) {
        __shared__ float s_out[NW - 1][NMT * NCG * 4 * Q4U_WARP];
        if (warp > 0) {
#pragma unroll
            for (int m = 0; m < NMT; ++m) {
#pragma unroll
                for (int cg = 0; cg < NCG; ++cg) {
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        s_out[warp - 1][((m * NCG + cg) * 4 + l) * Q4U_WARP + lane] = acc[m][cg][l];
                    }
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
            for (int m = 0; m < NMT; ++m) {
#pragma unroll
                for (int cg = 0; cg < NCG; ++cg) {
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        acc[m][cg][l] += s_out[w][((m * NCG + cg) * 4 + l) * Q4U_WARP + lane];
                    }
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < NMT; ++m) {
        if (rt0 + m >= n_rt) break;
        const int r0 = (rt0 + m) * G15_Q4U_TILE_ROWS + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
            const int c0 = col_offset + (cg0 + cg) * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (r0 < n_rows) {
                if (c0 < t_cols) y[(int64_t) c0 * y_ld + r0] = acc[m][cg][0];
                if (c1 < t_cols) y[(int64_t) c1 * y_ld + r0] = acc[m][cg][1];
            }
            if (r1 < n_rows) {
                if (c0 < t_cols) y[(int64_t) c0 * y_ld + r1] = acc[m][cg][2];
                if (c1 < t_cols) y[(int64_t) c1 * y_ld + r1] = acc[m][cg][3];
            }
        }
    }
}

// High-throughput prefill GEMM (T >= 256): CTA-shared unpacked u8 A-tile (zero __shfl_sync, LDS.128),
// async cp.async B/meta double buffering, exact per-32 quantization, hoisted per-256 bias correction.
// On RTX 3090 (sm_86): <3,2,2,8,2> hits 94.7/90.4/90.1 TOPS (161 regs, 0 spills, 32 KB SMEM).
template <int WY, int WX, int NMT, int NC, int MIN_CTA>
__launch_bounds__(WY * WX * 32, MIN_CTA)
static __global__ void k_q4u_gemm_u8s8_pf_sa(
        const uint8_t * __restrict__ w_q4u,
        const uint2   * __restrict__ b_q8,
        const float   * __restrict__ x_scale,
        const float   * __restrict__ x_sum,
        float         * __restrict__ y,
        int n_rows, int n_units, int ncg_chunk, int t_cols, int y_ld, int col_offset) {
    constexpr int NRT_CTA = WY * NMT;
    constexpr int NCG_CTA = WX * NC;
    constexpr int NT      = WY * WX * 32;

    const int lane = threadIdx.x;
    const int wy   = threadIdx.y;
    const int wx   = threadIdx.z;
    const int tid  = (wx * WY + wy) * 32 + lane;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_rt = n_rows / G15_Q4U_TILE_ROWS;
    const int rt0  = blockIdx.x * NRT_CTA;
    const int cg0  = blockIdx.y * NCG_CTA;

    __shared__ __align__(16) uint32_t s_a[2][NRT_CTA][2][32][4];
    __shared__ __align__(16) uint2    s_b[2][2][NCG_CTA][32];
    __shared__ __align__(16) float    s_xs[2][2][NCG_CTA * 8];
    __shared__ __align__(16) float    s_xm[2][2][NCG_CTA * 8];

    auto issue_stage = [&](int buf, int iu, int kc) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int k32 = iu * 8 + kc * 2 + h;
            const uint2 * bp = b_q8 + (int64_t) k32 * ncg_chunk * 32;
            for (int idx = tid; idx < NCG_CTA * 32; idx += NT) {
                const int cr = idx >> 5, ln = idx & 31, cg = cg0 + cr;
                if (cg < ncg_chunk) q4u_cp_async_8(&s_b[buf][h][cr][ln], bp + (int64_t) cg * 32 + ln);
                else s_b[buf][h][cr][ln] = make_uint2(0, 0);
            }
            for (int idx = tid; idx < NCG_CTA * 8; idx += NT) {
                const int cr = idx >> 3, gc = idx & 7, cg = cg0 + cr;
                const int64_t mi = ((int64_t) k32 * ncg_chunk + cg) * 8 + gc;
                if (cg < ncg_chunk) {
                    q4u_cp_async_4(&s_xs[buf][h][idx], x_scale + mi);
                    q4u_cp_async_4(&s_xm[buf][h][idx], x_sum + mi);
                } else {
                    s_xs[buf][h][idx] = 0.0f;
                    s_xm[buf][h][idx] = 0.0f;
                }
            }
        }
        q4u_cp_async_commit();
        for (int idx = tid; idx < NRT_CTA * 32; idx += NT) {
            const int m = idx >> 5, ln = idx & 31, rt = rt0 + m;
            uint4 aq = make_uint4(0, 0, 0, 0);
            if (rt < n_rt) {
                aq = __ldg((const uint4 *) (w_q4u + ((int64_t) rt * n_units + iu) * G15_Q4U_TILE_BYTES + kc * 512 + ln * 16));
            }
            const int lg = ln >> 2, lt = ln & 3;
            const int d0 = (lg << 2) | ((lt & 1) << 1), d1 = d0 | 1, aoff = (lt >= 2) ? 2 : 0;
            uint32_t * p00 = s_a[buf][m][0][d0] + aoff, * p01 = s_a[buf][m][0][d1] + aoff;
            uint32_t * p10 = s_a[buf][m][1][d0] + aoff, * p11 = s_a[buf][m][1][d1] + aoff;
            p00[0] = q4u_s4x4_to_u8x4(aq.x & 0xFFFFu); p00[1] = q4u_s4x4_to_u8x4(aq.y & 0xFFFFu);
            p01[0] = q4u_s4x4_to_u8x4(aq.x >> 16);     p01[1] = q4u_s4x4_to_u8x4(aq.y >> 16);
            p10[0] = q4u_s4x4_to_u8x4(aq.z & 0xFFFFu); p10[1] = q4u_s4x4_to_u8x4(aq.w & 0xFFFFu);
            p11[0] = q4u_s4x4_to_u8x4(aq.z >> 16);     p11[1] = q4u_s4x4_to_u8x4(aq.w >> 16);
        }
    };

    float acc[NMT][NC][4] = {{{0}}};
    float dm0_x[NMT], dm1_x[NMT], dm_m0[NMT], dm_m1[NMT];
    const int n_steps = n_units * 4;
    issue_stage(0, 0, 0);
    q4u_cp_async_wait<0>();
    __syncthreads();

    for (int iu = 0; iu < n_units; ++iu) {
#pragma unroll
        for (int m = 0; m < NMT; ++m) {
            const int rt = rt0 + wy * NMT + m;
            if (rt < n_rt) {
                const uint8_t * tile = w_q4u + ((int64_t) rt * n_units + iu) * G15_Q4U_TILE_BYTES;
                const half2  * dp = (const half2  *) (tile + G15_Q4U_DM_OFFSET);
                const uchar2 * sp = (const uchar2 *) (tile + G15_Q4U_SM_OFFSET);
                const float2 d0 = __half22float2(dp[g]);
                const float2 d1 = __half22float2(dp[g + 8]);
                const uchar2 s0 = sp[g];
                const uchar2 s1 = sp[g + 8];
                dm0_x[m] = d0.x * float(s0.x); dm1_x[m] = d1.x * float(s1.x);
                dm_m0[m] = d0.y * float(s0.y); dm_m1[m] = d1.y * float(s1.y);
            } else {
                dm0_x[m] = dm1_x[m] = dm_m0[m] = dm_m1[m] = 0.0f;
            }
        }
        float sxm0[NC] = {0}, sxm1[NC] = {0};
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            const int step = iu * 4 + kc;
            const int cur  = step & 1;
            const int nxt  = cur ^ 1;
            if (step + 1 < n_steps) {
                issue_stage(nxt, (kc == 3) ? (iu + 1) : iu, (kc == 3) ? 0 : (kc + 1));
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t a_reg[NMT][4];
#pragma unroll
                for (int m = 0; m < NMT; ++m) {
                    const uint4 av = *((const uint4 *) s_a[cur][wy * NMT + m][h][lane]);
                    a_reg[m][0] = av.x; a_reg[m][1] = av.y; a_reg[m][2] = av.z; a_reg[m][3] = av.w;
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int cr = wx * NC + c;
                    const uint2 bf = s_b[cur][h][cr][lane];
                    const float xs0 = s_xs[cur][h][cr * 8 + 2 * t];
                    const float xs1 = s_xs[cur][h][cr * 8 + 2 * t + 1];
                    sxm0[c] = fmaf(xs0, s_xm[cur][h][cr * 8 + 2 * t], sxm0[c]);
                    sxm1[c] = fmaf(xs1, s_xm[cur][h][cr * 8 + 2 * t + 1], sxm1[c]);
#pragma unroll
                    for (int m = 0; m < NMT; ++m) {
                        int d[4] = {0, 0, 0, 0};
                        q4u_mma_u8_s8(d, a_reg[m], bf.x, bf.y);
                        acc[m][c][0] = fmaf(float(d[0]), xs0 * dm0_x[m], acc[m][c][0]);
                        acc[m][c][1] = fmaf(float(d[1]), xs1 * dm0_x[m], acc[m][c][1]);
                        acc[m][c][2] = fmaf(float(d[2]), xs0 * dm1_x[m], acc[m][c][2]);
                        acc[m][c][3] = fmaf(float(d[3]), xs1 * dm1_x[m], acc[m][c][3]);
                    }
                }
            }
            if (step + 1 < n_steps) {
                q4u_cp_async_wait<0>();
                __syncthreads();
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int m = 0; m < NMT; ++m) {
                acc[m][c][0] = fmaf(-sxm0[c], dm_m0[m], acc[m][c][0]);
                acc[m][c][1] = fmaf(-sxm1[c], dm_m0[m], acc[m][c][1]);
                acc[m][c][2] = fmaf(-sxm0[c], dm_m1[m], acc[m][c][2]);
                acc[m][c][3] = fmaf(-sxm1[c], dm_m1[m], acc[m][c][3]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < NMT; ++m) {
        const int rt = rt0 + wy * NMT + m;
        if (rt >= n_rt) break;
        const int r0 = rt * G15_Q4U_TILE_ROWS + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int cg = cg0 + wx * NC + c;
            if (cg >= ncg_chunk) break;
            const int c0 = col_offset + cg * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (r0 < n_rows) {
                if (c0 < t_cols) y[(int64_t) c0 * y_ld + r0] = acc[m][c][0];
                if (c1 < t_cols) y[(int64_t) c1 * y_ld + r0] = acc[m][c][1];
            }
            if (r1 < n_rows) {
                if (c0 < t_cols) y[(int64_t) c0 * y_ld + r1] = acc[m][c][2];
                if (c1 < t_cols) y[(int64_t) c1 * y_ld + r1] = acc[m][c][3];
            }
        }
    }
}

// Fast prefill GEMM (T > 32): on-the-fly Q4U -> u8 unpack + m16n8k32.u8.s8 Tensor Cores
// with per-32 Q8_1 activations, direct FP32 accumulation (low register pressure, >=2 CTAs/SM).
template <int WY, int WX, int NC>
static __global__ void k_q4u_gemm_u8s8_pf_dir(
        const uint8_t * __restrict__ w_q4u,
        const uint2   * __restrict__ b_q8,
        const float   * __restrict__ x_scale,
        const float   * __restrict__ x_sum,
        float         * __restrict__ y,
        int n_rows, int n_units, int ncg_chunk, int t_cols, int y_ld, int col_offset) {
    constexpr int NCG_CTA = WX * NC;
    constexpr int NT      = WY * WX * 32;
    const int lane = threadIdx.x;
    const int wy   = threadIdx.y;
    const int wx   = threadIdx.z;
    const int tid  = (wx * WY + wy) * 32 + lane;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int n_rt = n_rows / G15_Q4U_TILE_ROWS;
    const int rt   = blockIdx.x * WY + wy;
    const int cg0  = blockIdx.y * NCG_CTA;
    const bool valid_rt = (rt < n_rt);

    const int src_lo = (g << 2) | (t >> 1);
    const int src_hi = (g << 2) | (2 + (t >> 1));
    const int sh16   = (t & 1) ? 16 : 0;

    __shared__ uint2 s_b[2][NCG_CTA][32];
    __shared__ float s_xs[2][NCG_CTA * 8];
    __shared__ float s_xm[2][NCG_CTA * 8];

    auto load_b = [&](int buf, int k32) {
        const uint2 * bp = b_q8 + (int64_t) k32 * ncg_chunk * 32;
#pragma unroll
        for (int idx = tid; idx < NCG_CTA * 32; idx += NT) {
            const int c_rel = idx >> 5;
            const int ln    = idx & 31;
            const int cg    = cg0 + c_rel;
            s_b[buf][c_rel][ln] = (cg < ncg_chunk) ? __ldg(bp + (int64_t) cg * 32 + ln) : make_uint2(0, 0);
        }
        for (int idx = tid; idx < NCG_CTA * 8; idx += NT) {
            const int c_rel = idx >> 3;
            const int g_col = idx & 7;
            const int cg    = cg0 + c_rel;
            const int64_t mi = ((int64_t) k32 * ncg_chunk + cg) * 8 + g_col;
            s_xs[buf][idx] = (cg < ncg_chunk) ? __ldg(x_scale + mi) : 0.0f;
            s_xm[buf][idx] = (cg < ncg_chunk) ? __ldg(x_sum   + mi) : 0.0f;
        }
    };

    const int n_k32 = n_units * 8;
    load_b(0, 0);
    __syncthreads();

    float acc[NC][4] = {{0}};

    for (int iu = 0; iu < n_units; ++iu) {
        const uint8_t * tile = w_q4u + ((int64_t) rt * n_units + iu) * G15_Q4U_TILE_BYTES;
        float2 dm0 = make_float2(0.0f, 0.0f), dm1 = make_float2(0.0f, 0.0f);
        float dm_m0 = 0.0f, dm_m1 = 0.0f;
        if (valid_rt) {
            const half2  * dm_ptr = (const half2  *) (tile + G15_Q4U_DM_OFFSET);
            const uchar2 * sm_ptr = (const uchar2 *) (tile + G15_Q4U_SM_OFFSET);
            const float2 raw0 = __half22float2(dm_ptr[g]);
            const float2 raw1 = __half22float2(dm_ptr[g + 8]);
            const uchar2 sm0 = sm_ptr[g];
            const uchar2 sm1 = sm_ptr[g + 8];
            dm0.x = raw0.x * float(sm0.x);
            dm1.x = raw1.x * float(sm1.x);
            dm_m0 = raw0.y * float(sm0.y);
            dm_m1 = raw1.y * float(sm1.y);
        }

#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            const uint4 aq = valid_rt ? __ldg((const uint4 *) (tile + kc * 512 + lane * 16)) : make_uint4(0, 0, 0, 0);
            for (int half32 = 0; half32 < 2; ++half32) {
                const int k32 = iu * 8 + kc * 2 + half32;
                const int cur = k32 & 1;
                const int nxt = cur ^ 1;
                if (k32 + 1 < n_k32) {
                    load_b(nxt, k32 + 1);
                }
                const uint32_t w0 = half32 ? aq.z : aq.x;
                const uint32_t w1 = half32 ? aq.w : aq.y;
                const uint32_t a[4] = {
                    q4u_s4x4_to_u8x4((__shfl_sync(0xffffffffu, w0, src_lo) >> sh16) & 0xFFFFu),
                    q4u_s4x4_to_u8x4((__shfl_sync(0xffffffffu, w1, src_lo) >> sh16) & 0xFFFFu),
                    q4u_s4x4_to_u8x4((__shfl_sync(0xffffffffu, w0, src_hi) >> sh16) & 0xFFFFu),
                    q4u_s4x4_to_u8x4((__shfl_sync(0xffffffffu, w1, src_hi) >> sh16) & 0xFFFFu)
                };

#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int c_rel = wx * NC + c;
                    const uint2 bf = s_b[cur][c_rel][lane];
                    int d[4] = {0, 0, 0, 0};
                    q4u_mma_u8_s8(d, a, bf.x, bf.y);
                    const float xs0 = s_xs[cur][c_rel * 8 + 2 * t];
                    const float xs1 = s_xs[cur][c_rel * 8 + 2 * t + 1];
                    const float xm0 = s_xm[cur][c_rel * 8 + 2 * t];
                    const float xm1 = s_xm[cur][c_rel * 8 + 2 * t + 1];
                    acc[c][0] += xs0 * (float(d[0]) * dm0.x - xm0 * dm_m0);
                    acc[c][1] += xs1 * (float(d[1]) * dm0.x - xm1 * dm_m0);
                    acc[c][2] += xs0 * (float(d[2]) * dm1.x - xm0 * dm_m1);
                    acc[c][3] += xs1 * (float(d[3]) * dm1.x - xm1 * dm_m1);
                }
                __syncthreads();
            }
        }
    }

    if (!valid_rt) return;
    const int r0 = rt * G15_Q4U_TILE_ROWS + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int cg = cg0 + wx * NC + c;
        if (cg >= ncg_chunk) break;
        const int c0 = col_offset + cg * 8 + 2 * t;
        const int c1 = c0 + 1;
        if (r0 < n_rows) {
            if (c0 < t_cols) y[(int64_t) c0 * y_ld + r0] = acc[c][0];
            if (c1 < t_cols) y[(int64_t) c1 * y_ld + r0] = acc[c][1];
        }
        if (r1 < n_rows) {
            if (c0 < t_cols) y[(int64_t) c0 * y_ld + r1] = acc[c][2];
            if (c1 < t_cols) y[(int64_t) c1 * y_ld + r1] = acc[c][3];
        }
    }
}

// Legacy fallback prefill kernel (LLAMA_G15_Q4U_S4_PF_S8=0).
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
        const half2  * dm_ptr = (const half2  *) (tile + G15_Q4U_DM_OFFSET);
        const uchar2 * sm_ptr = (const uchar2 *) (tile + G15_Q4U_SM_OFFSET);
        const float2 dm0 = __half22float2(dm_ptr[g]);
        const float2 dm1 = __half22float2(dm_ptr[g + 8]);
        const uchar2 sm0 = sm_ptr[g];
        const uchar2 sm1 = sm_ptr[g + 8];
        const float d0 = dm0.x * float(sm0.x);
        const float d1 = dm1.x * float(sm1.x);
        const float z0 = 8.0f * d0 - dm0.y * float(sm0.y);
        const float z1 = 8.0f * d1 - dm1.y * float(sm1.y);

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
            acc[cg][0] += xs0 * (float(ct0) * d0 + xm0 * z0);
            acc[cg][1] += xs1 * (float(ct1) * d0 + xm1 * z0);
            acc[cg][2] += xs0 * (float(ct2) * d1 + xm0 * z1);
            acc[cg][3] += xs1 * (float(ct3) * d1 + xm1 * z1);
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

static size_t q4u_scratch_bytes_pf_s8(int n_cols, int t_chunk) {
    const int n_k32 = n_cols / 32;
    const int ncg = (t_chunk + 7) / 8;
    const size_t b_bytes = (size_t) n_k32 * ncg * 32 * sizeof(uint2);
    const size_t s_bytes = (size_t) n_k32 * ncg * 8 * sizeof(float);
    return ((b_bytes + 255) & ~size_t(255)) + 2 * ((s_bytes + 255) & ~size_t(255));
}

template <int P>
static void q4u_dispatch_small_t(
        const uint8_t * w_q4u, const uint2 * b_frag, const float * x_scale, const float * x_sum,
        float * y_f32, int n_rows, int n_cols, int n_units, int ncg, int t_cols, int y_ld, int col0,
        cudaStream_t stream) {
    const int n_rt = n_rows / G15_Q4U_TILE_ROWS;
    if (ncg == 1) {
        if (n_rows >= 32768) {
            k_q4u_gemm_s4<P, 1, 2, 2><<<dim3((n_rt + 1) / 2, 1), dim3(32, 2), 0, stream>>>(
                w_q4u, b_frag, x_scale, x_sum, y_f32, n_rows, n_units, t_cols, y_ld, col0);
        } else if (n_cols >= 16384) {
            k_q4u_gemm_s4<P, 1, 4, 2><<<dim3((n_rt + 1) / 2, 1), dim3(32, 4), 0, stream>>>(
                w_q4u, b_frag, x_scale, x_sum, y_f32, n_rows, n_units, t_cols, y_ld, col0);
        } else if (n_rows >= 16384) {
            k_q4u_gemm_s4<P, 1, 2, 2><<<dim3((n_rt + 1) / 2, 1), dim3(32, 2), 0, stream>>>(
                w_q4u, b_frag, x_scale, x_sum, y_f32, n_rows, n_units, t_cols, y_ld, col0);
        } else if (n_rows <= 4096) {
            k_q4u_gemm_s4<P, 1, 8, 1><<<dim3(n_rt, 1), dim3(32, 8), 0, stream>>>(
                w_q4u, b_frag, x_scale, x_sum, y_f32, n_rows, n_units, t_cols, y_ld, col0);
        } else {
            k_q4u_gemm_s4<P, 1, 4, 2><<<dim3((n_rt + 1) / 2, 1), dim3(32, 4), 0, stream>>>(
                w_q4u, b_frag, x_scale, x_sum, y_f32, n_rows, n_units, t_cols, y_ld, col0);
        }
    } else {
        k_q4u_gemm_s4<P, 2, 4, 2><<<dim3((n_rt + 1) / 2, 1), dim3(32, 4), 0, stream>>>(
            w_q4u, b_frag, x_scale, x_sum, y_f32, n_rows, n_units, t_cols, y_ld, col0);
    }
}

// [Q4U-COMPACT] exact inverse of k_q4u_pack_tiles: restores 16 Q4_K blocks with their original (d, dmin) and uniform
// 6-bit (s0, m0) across all 8 sub-blocks, matching the input Q4_K bytes bit for bit.
static __global__ void k_q4u_unpack_tiles(const uint8_t * src, block_q4_K * dst, int n_units) {
    const int rt   = blockIdx.y;
    const int iu   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int kc   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int row0 = rt * G15_Q4U_TILE_ROWS;

    const uint8_t * tile = src + ((int64_t) rt * n_units + iu) * G15_Q4U_TILE_BYTES;
    const uint4 packed = *((const uint4 *) (tile + kc * 512 + lane * 16));

    block_q4_K * b0 = dst + (int64_t) (row0 + g) * n_units + iu;
    block_q4_K * b1 = dst + (int64_t) (row0 + g + 8) * n_units + iu;

    // stored nibbles are q ^ 8; byte j of a Q4_K qs run = low nibble (element j) | high nibble (element j + 32)
    const uint32_t lo0 = packed.x ^ 0x88888888u, hi0 = packed.z ^ 0x88888888u;
    const uint32_t lo1 = packed.y ^ 0x88888888u, hi1 = packed.w ^ 0x88888888u;
    uint32_t r0[2] = {0u, 0u};
    uint32_t r1[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t v0 = ((lo0 >> (4 * j)) & 0x0Fu) | (((hi0 >> (4 * j)) & 0x0Fu) << 4);
        const uint32_t v1 = ((lo1 >> (4 * j)) & 0x0Fu) | (((hi1 >> (4 * j)) & 0x0Fu) << 4);
        r0[j >> 2] |= v0 << (8 * (j & 3));
        r1[j >> 2] |= v1 << (8 * (j & 3));
    }
    *((uint2 *) (b0->qs + 32 * kc + 8 * t)) = make_uint2(r0[0], r0[1]);
    *((uint2 *) (b1->qs + 32 * kc + 8 * t)) = make_uint2(r1[0], r1[1]);

    if (tid < G15_Q4U_TILE_ROWS) {
        block_q4_K * br = dst + (int64_t) (row0 + tid) * n_units + iu;
        const half2   dm = ((const half2  *) (tile + G15_Q4U_DM_OFFSET))[tid];
        const uchar2  sm = ((const uchar2 *) (tile + G15_Q4U_SM_OFFSET))[tid];
        const uint32_t s0 = sm.x & 63u;
        const uint32_t m0 = sm.y & 63u;
        br->dm = dm;
        // 6-bit scales: sc[0..7] = s0, m[0..7] = m0 (exact inverse of q4u_unpack_scales)
        const uint8_t s_lo  = (uint8_t) (s0 | ((s0 >> 4) << 6));
        const uint8_t m_lo  = (uint8_t) (m0 | ((m0 >> 4) << 6));
        const uint8_t s_hi  = (uint8_t) ((s0 & 0x0Fu) | ((m0 & 0x0Fu) << 4));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            br->scales[j]     = s_lo;
            br->scales[j + 4] = m_lo;
            br->scales[j + 8] = s_hi;
        }
    }
}

} // namespace

bool g15_q4u_s4_enabled() {
    static const bool on = q4u_env_int("LLAMA_G15_Q4U_S4", 0) != 0;
    return on;
}

int g15_q4u_s4_planes() {
    // Default to 4 planes (16-bit signed activations) — 3 planes (12-bit) loses precision on model outlier activations.
    static const int p = (q4u_env_int("LLAMA_G15_Q4U_S4_PLANES", 4) == 3) ? 3 : 4;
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
    ggml_cuda_q4u_igemm_on_buffer_free(buffer);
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
    if (t_cols > 32 && q4u_pf_s8_enabled()) {
        return q4u_scratch_bytes_pf_s8(n_cols, std::min(t_cols, Q4U_PF_CHUNK));
    }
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

void g15_q4u_s4_unpack_raw(const void * src_q4u, void * dst_q4k,
                           int n_rows, int n_cols, cudaStream_t stream) {
    GGML_ASSERT(n_rows > 0 && n_cols > 0 && (n_rows % G15_Q4U_TILE_ROWS) == 0 && (n_cols % G15_Q4U_GROUP_K) == 0);
    const int n_units = n_cols / G15_Q4U_GROUP_K;
    k_q4u_unpack_tiles<<<dim3(n_units, n_rows / G15_Q4U_TILE_ROWS), 128, 0, stream>>>(
            (const uint8_t *) src_q4u, (block_q4_K *) dst_q4k, n_units);
    CUDA_CHECK(cudaGetLastError());
}

void g15_q4u_s4_gemm_raw(const void * w_q4u, const float * x_f32, float * y_f32,
                         int n_rows, int n_cols, int t_cols, int x_ld, int y_ld,
                         int planes, int mode, void * act_scratch, size_t act_scratch_bytes,
                         cudaStream_t stream) {
    GGML_UNUSED(mode);
    const int n_units = n_cols / G15_Q4U_GROUP_K;
    if (t_cols > 32 && q4u_pf_s8_enabled()) {
        const int n_k32 = n_cols / 32;
        const int n_rt  = n_rows / G15_Q4U_TILE_ROWS;
        for (int col0 = 0; col0 < t_cols; col0 += Q4U_PF_CHUNK) {
            const int tc  = std::min(Q4U_PF_CHUNK, t_cols - col0);
            const int ncg = (tc + 7) / 8;
            const size_t need = q4u_scratch_bytes_pf_s8(n_cols, tc);
            GGML_ASSERT(act_scratch_bytes >= need);

            char * ptr = (char *) act_scratch;
            const size_t b_bytes = ((size_t) n_k32 * ncg * 32 * sizeof(uint2) + 255) & ~size_t(255);
            const size_t s_bytes = ((size_t) n_k32 * ncg * 8 * sizeof(float) + 255) & ~size_t(255);
            uint2 * b_q8    = (uint2 *) ptr;
            float * x_scale = (float *) (ptr + b_bytes);
            float * x_sum   = (float *) (ptr + b_bytes + s_bytes);

            k_q4u_quant_q8_32<<<dim3((n_k32 + 3) / 4, ncg * 8), 128, 0, stream>>>(
                x_f32 + (int64_t) col0 * x_ld, b_q8, x_scale, x_sum, n_k32, ncg, tc, x_ld);
            if (tc >= 256 && q4u_pf_v7_enabled()) {
                k_q4u_gemm_u8s8_pf_sa<3, 2, 2, 8, 2><<<dim3((n_rt + 5) / 6, (ncg + 15) / 16), dim3(32, 3, 2), 0, stream>>>(
                    (const uint8_t *) w_q4u, b_q8, x_scale, x_sum, y_f32, n_rows, n_units, ncg, t_cols, y_ld, col0);
            } else if (n_rows >= 16384) {
                k_q4u_gemm_u8s8_pf_dir<4, 2, 8><<<dim3((n_rt + 3) / 4, (ncg + 15) / 16), dim3(32, 4, 2), 0, stream>>>(
                    (const uint8_t *) w_q4u, b_q8, x_scale, x_sum, y_f32, n_rows, n_units, ncg, t_cols, y_ld, col0);
            } else {
                k_q4u_gemm_u8s8_pf_dir<4, 2, 4><<<dim3((n_rt + 3) / 4, (ncg + 7) / 8), dim3(32, 4, 2), 0, stream>>>(
                    (const uint8_t *) w_q4u, b_q8, x_scale, x_sum, y_f32, n_rows, n_units, ncg, t_cols, y_ld, col0);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int chunk_max = (t_cols > 32) ? 64 : 16;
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
            if (ncg <= 2) q4u_dispatch_small_t<4>((const uint8_t *) w_q4u, b_frag, x_scale, x_sum, y_f32, n_rows, n_cols, n_units, ncg, t_cols, y_ld, col0, stream);
            else          k_q4u_gemm_s4_pf<4><<<gdim, bdim, 0, stream>>>((const uint8_t *) w_q4u, b_frag, x_scale, x_sum, y_f32, n_rows, n_units, t_cols, y_ld, col0, ncg);
        } else {
            k_q4u_quant_act<3><<<qgrid, 256, 0, stream>>>(x_f32 + (int64_t) col0 * x_ld, b_frag, x_scale, x_sum, n_units, tc, x_ld);
            if (ncg <= 2) q4u_dispatch_small_t<3>((const uint8_t *) w_q4u, b_frag, x_scale, x_sum, y_f32, n_rows, n_cols, n_units, ncg, t_cols, y_ld, col0, stream);
            else          k_q4u_gemm_s4_pf<3><<<gdim, bdim, 0, stream>>>((const uint8_t *) w_q4u, b_frag, x_scale, x_sum, y_f32, n_rows, n_units, t_cols, y_ld, col0, ncg);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------------------------------
// [Q4U-COMPACT] LLAMA_G15_Q4U_S4_COMPACT=1 (with LLAMA_G15_Q4U_S4=1, default off): eligible Q4_K weights get a 134 B/block
// allocation and are packed while they upload, so the 144 B original is never resident. The lazy path packs in place
// inside the 144 B allocation, which keeps 10 B/block of dead space (about 1.0 GiB on a 30B dense model) and briefly
// allocates a second copy of each tensor. Eligibility is decided from the tensor alone (alloc size and upload must agree).
// A file whose Q4_K scales are not uniform per 256 aborts at load with a message: unset the switch for such files.
// ---------------------------------------------------------------------------------------------------------------------
static bool q4u_compact_env() {
    static const bool on = g15_q4u_s4_enabled() && q4u_env_int("LLAMA_G15_Q4U_S4_COMPACT", 0) != 0;
    return on;
}

bool g15_q4u_s4_mmq_enabled() {
    static const bool on = q4u_env_int("GGML_CUDA_Q4U_MMQ", 1) != 0;
    return g15_q4u_s4_enabled() && on;
}

bool g15_q4u_s4_weight_eligible(const ggml_tensor * t) {
    if (t == nullptr || t->type != GGML_TYPE_Q4_K || t->op != GGML_OP_NONE || t->view_src != nullptr) {
        return false;
    }
    if (t->ne[2] != 1 || t->ne[3] != 1 || t->ne[1] < G15_Q4U_TILE_ROWS || t->ne[0] > INT_MAX || t->ne[1] > INT_MAX ||
            (t->ne[0] % G15_Q4U_GROUP_K) != 0 || (t->ne[1] % G15_Q4U_TILE_ROWS) != 0) {
        return false;
    }
    const int64_t n_units = t->ne[0] / G15_Q4U_GROUP_K;
    if (t->nb[0] != sizeof(block_q4_K) || t->nb[1] != (size_t) n_units * sizeof(block_q4_K)) {
        return false;
    }
    static const bool skip_head = q4u_env_int("LLAMA_G15_Q4U_S4_SKIP_HEAD", 0) != 0;
    const bool blk  = strncmp(t->name, "blk.", 4) == 0;
    const bool head = strcmp(t->name, "output.weight") == 0;
    if ((!blk && !head) || (head && skip_head) || strstr(t->name, ".lora") != nullptr) {
        return false;
    }
    return true;
}

bool g15_q4u_s4_compact_candidate(int device, const ggml_tensor * t) {
    if (!q4u_compact_env() || !g15_q4u_s4_weight_eligible(t)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    return cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_HOPPER;
}

size_t g15_q4u_s4_compact_bytes(const ggml_tensor * t) {
    return (size_t) t->ne[1] * (size_t) (t->ne[0] / G15_Q4U_GROUP_K) * G15_Q4U_BLK_BYTES;
}

static constexpr int Q4U_UP_SLAB_ROWS = 512; // rows packed per staging slab (a multiple of the 16-row tile)

static std::mutex                                       g_q4u_up_mu;
static std::unordered_map<const ggml_tensor *, size_t>  g_q4u_up_got;          // bytes received per tensor in flight
static void *                                           g_q4u_up_stage[GGML_CUDA_MAX_DEVICES]     = {};
static size_t                                           g_q4u_up_stage_cap[GGML_CUDA_MAX_DEVICES] = {};
static int *                                            g_q4u_up_bad[GGML_CUDA_MAX_DEVICES]       = {};
static std::atomic<uint64_t>                            g_q4u_compact_count{0};
static std::atomic<uint64_t>                            g_q4u_compact_saved{0};

bool g15_q4u_s4_compact_upload(ggml_backend_buffer_t buffer, int device, ggml_tensor * t, const void * data,
                               size_t offset, size_t size, cudaStream_t stream) {
    if (!q4u_compact_env() || buffer == nullptr || ggml_backend_buffer_get_type(buffer) != ggml_backend_cuda_buffer_type(device) ||
            !g15_q4u_s4_compact_candidate(device, t)) {
        return false;
    }
    const int    n_rows    = (int) t->ne[1];
    const int    n_cols    = (int) t->ne[0];
    const int    n_units   = n_cols / G15_Q4U_GROUP_K;
    const size_t row_bytes = (size_t) n_units * sizeof(block_q4_K);
    const size_t total     = ggml_nbytes(t);
    const size_t slab_max  = (size_t) Q4U_UP_SLAB_ROWS * row_bytes;

    std::lock_guard<std::mutex> lk(g_q4u_up_mu);
    size_t & got = g_q4u_up_got[t];
    if (offset != got || offset + size > total) {
        GGML_ABORT("g15-q4u-s4: compact upload of %s must arrive in order (offset %zu size %zu, expected offset %zu of %zu)",
                t->name, offset, size, got, total);
    }
    if (g_q4u_up_stage_cap[device] < slab_max) {
        if (g_q4u_up_stage[device] != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(g_q4u_up_stage[device]));
        }
        CUDA_CHECK(cudaMalloc(&g_q4u_up_stage[device], slab_max));
        g_q4u_up_stage_cap[device] = slab_max;
    }
    if (g_q4u_up_bad[device] == nullptr) {
        CUDA_CHECK(cudaMalloc(&g_q4u_up_bad[device], sizeof(int)));
    }
    char * stage = (char *) g_q4u_up_stage[device];
    int  * bad   = g_q4u_up_bad[device];
    if (got == 0) {
        CUDA_CHECK(cudaMemsetAsync(bad, 0, sizeof(int), stream));
    }

    const char * src  = (const char *) data;
    size_t       left = size;
    while (left > 0) {
        const size_t slab0    = (got / slab_max) * slab_max;
        const size_t in_slab  = got - slab0;
        const size_t slab_len = std::min(slab_max, total - slab0);
        const size_t n        = std::min(left, slab_len - in_slab);
        CUDA_CHECK(ggml_cuda_memcpy_h2d_async(stage + in_slab, src, n, stream));
        src  += n;
        left -= n;
        got  += n;
        if (got - slab0 == slab_len) {
            const int     rows     = (int) (slab_len / row_bytes);
            const int64_t n_blocks = (int64_t) rows * n_units;
            const int64_t tile0    = (int64_t) (slab0 / row_bytes) / G15_Q4U_TILE_ROWS;
            const int grid_chk = (int) std::min<int64_t>((n_blocks + 255) / 256, 4096);
            k_q4u_check_uniform<<<grid_chk, 256, 0, stream>>>((const block_q4_K *) stage, n_blocks, bad);
            k_q4u_pack_tiles<<<dim3(n_units, rows / G15_Q4U_TILE_ROWS), 128, 0, stream>>>(
                    (const block_q4_K *) stage, (uint8_t *) t->data + tile0 * n_units * G15_Q4U_TILE_BYTES, rows, n_units);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    if (got < total) {
        return true;
    }
    g_q4u_up_got.erase(t);
    int h_bad = 0;
    CUDA_CHECK(cudaMemcpyAsync(&h_bad, bad, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (h_bad != 0) {
        GGML_ABORT("g15-q4u-s4: LLAMA_G15_Q4U_S4_COMPACT=1 but %s has Q4_K sub-block scales that differ inside a 256 block; "
                   "this file cannot use the compact layout (unset LLAMA_G15_Q4U_S4_COMPACT)", t->name);
    }
    const size_t cbytes = g15_q4u_s4_compact_bytes(t);
    {
        std::lock_guard<std::mutex> lk2(g_q4u_mu);
        g_q4u_map[t->data] = q4u_entry{t->data, cbytes, buffer, device, n_rows, n_cols, true, false};
    }
    g_q4u_any_packed.store(true, std::memory_order_release);
    const uint64_t cnt   = g_q4u_compact_count.fetch_add(1, std::memory_order_relaxed) + 1;
    const uint64_t saved = g_q4u_compact_saved.fetch_add(total - cbytes, std::memory_order_relaxed) + (total - cbytes);
    if (cnt == 1 || cnt % 100 == 0) {
        GGML_LOG_INFO("g15-q4u-s4: COMPACT (LLAMA_G15_Q4U_S4_COMPACT=1) packed %llu weights at load, resident saving %.1f MiB\n",
                (unsigned long long) cnt, double(saved) / (1024.0 * 1024.0));
    }
    return true;
}

bool g15_q4u_s4_is_packed(const ggml_tensor * t) {
    if (!g15_q4u_s4_active() || t == nullptr || t->view_src != nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g_q4u_mu);
    auto it = g_q4u_map.find(t->data);
    return it != g_q4u_map.end() && it->second.packed;
}

bool g15_q4u_s4_is_compact(const ggml_tensor * t) {
    if (!q4u_compact_env() || t == nullptr) {
        return false;
    }
    const ggml_tensor * b = t->view_src ? t->view_src : t;
    std::lock_guard<std::mutex> lk(g_q4u_mu);
    auto it = g_q4u_map.find(b->data);
    return it != g_q4u_map.end() && it->second.packed && it->second.bytes < ggml_nbytes(b);
}

void g15_q4u_s4_log_compact_summary() {
    const uint64_t cnt = g_q4u_compact_count.load(std::memory_order_relaxed);
    if (cnt > 0) {
        GGML_LOG_INFO("g15-q4u-s4: COMPACT total %llu weights packed at load, resident saving %.1f MiB\n",
                (unsigned long long) cnt, double(g_q4u_compact_saved.load(std::memory_order_relaxed)) / (1024.0 * 1024.0));
    }
}

void g15_q4u_s4_unpack_q4k(const ggml_tensor * t, void * dst, cudaStream_t stream) {
    const int n_rows  = (int) t->ne[1];
    const int n_units = (int) (t->ne[0] / G15_Q4U_GROUP_K);
    k_q4u_unpack_tiles<<<dim3(n_units, n_rows / G15_Q4U_TILE_ROWS), 128, 0, stream>>>(
            (const uint8_t *) t->data, (block_q4_K *) dst, n_units);
    CUDA_CHECK(cudaGetLastError());
}

// [Q4U-PF-STOCK] LLAMA_G15_Q4U_S4_PF_STOCK=1 (default off): products with at least LLAMA_G15_Q4U_S4_PF_STOCK_MIN (512)
// columns are declined by the s4 kernels; the caller rebuilds the Q4_K bytes of the weight in a pool buffer
// (g15_q4u_s4_unpack_q4k, about 1% of a 4096-token ubatch) and runs the stock MMQ path, which is faster than the u8.s8
// prefill GEMM on Ampere. Weights above LLAMA_G15_Q4U_S4_PF_STOCK_MAX_MIB (256) stay on the s4 path (LM head).
static bool q4u_pf_stock_wants(const ggml_tensor * src0, int t_cols) {
    static const int    on      = q4u_env_int("LLAMA_G15_Q4U_S4_PF_STOCK", 0);
    static const int    min_t   = std::max(33, q4u_env_int("LLAMA_G15_Q4U_S4_PF_STOCK_MIN", 512));
    static const size_t max_b   = (size_t) std::max(1, q4u_env_int("LLAMA_G15_Q4U_S4_PF_STOCK_MAX_MIB", 256)) << 20;
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (on == 0 || t_cols < min_t || ggml_nbytes(src0) > max_b) {
        return false;
    }
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("g15-q4u-s4: ENGAGED LLAMA_G15_Q4U_S4_PF_STOCK=1 (stock Q4_K kernels for >= %d columns, weights <= %zu MiB)\n",
                min_t, max_b >> 20);
    }
    return true;
}

bool g15_q4u_s4_pf_stock_takes(const ggml_tensor * src0, int t_cols) {
    static const bool igemm_on = q4u_env_int("GGML_CUDA_Q4U_IGEMM", 0) != 0;
    return !igemm_on && g15_q4u_s4_mmq_enabled() && g15_q4u_s4_is_packed(src0) && q4u_pf_stock_wants(src0, t_cols);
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
    // Only model weights are packed (same names as the compact upload). Other Q4_K tensors in weight buffers, such as the
    // draft vocabulary compact head, get rows rewritten raw in Q4_K at run time and must keep the Q4_K layout.
    if (strncmp(src0->name, "blk.", 4) != 0 && strcmp(src0->name, "output.weight") != 0) {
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
        const uint64_t delta_b = sizeof(block_q4_K) - G15_Q4U_BLK_BYTES;
        const uint64_t saved = g_q4u_bytes_saved.fetch_add((uint64_t) n_rows * n_units * delta_b, std::memory_order_relaxed) + (uint64_t) n_rows * n_units * delta_b;
        if (cnt == 1) {
            g15_q4u_s4_log_compact_summary();
        }
        if (cnt == 1 || cnt == 417 || cnt % 100 == 0) {
            GGML_LOG_INFO("g15-q4u-s4: ENGAGED (LLAMA_G15_Q4U_S4=1, planes=%d, pf_s8=%d, pf_v7=%d), packed %llu tensors, logical read reduction %.1f MiB\n",
                    g15_q4u_s4_planes(), q4u_pf_s8_enabled() ? 1 : 0, q4u_pf_v7_enabled() ? 1 : 0, (unsigned long long) cnt, double(saved) / (1024.0 * 1024.0));
        }
    }

    if (ggml_cuda_q4u_igemm_try_q4u(ctx, src0, src1, dst)) {
        return true;
    }

    if (q4u_pf_stock_wants(src0, (int) src1->ne[1])) {
        return false; // the caller unpacks to Q4_K and runs the stock kernels (g15_q4u_s4_is_packed)
    }
    if (src1->ne[1] <= 32 && g15_u4v_mul_mat(ctx, src0->data, (int) src0->ne[1], (int) src0->ne[0], src1, dst)) {
        return true;
    }

    const int planes = g15_q4u_s4_planes();
    const int n_rows = (int) src0->ne[1];
    const int n_cols = (int) src0->ne[0];
    const int t_cols = (int) src1->ne[1];
    const int x_ld   = (int) (src1->nb[1] / sizeof(float));
    const int y_ld   = (int) (dst->nb[1] / sizeof(float));
    const int ashare = q4u_act_share_mode();
    const bool use_pf_s8 = (t_cols > 32 && q4u_pf_s8_enabled());

    if (ashare > 0 && ((t_cols <= 32 && !use_pf_s8) || (ashare >= 2 && use_pf_s8))) {
        if (!g_q4u_act_logged.test_and_set(std::memory_order_relaxed)) {
            GGML_LOG_INFO("g15-q4u-s4: ENGAGED LLAMA_G15_Q4U_S4_ACT_SHARE=%d\n", ashare);
        }
        const int n_units = n_cols / G15_Q4U_GROUP_K;
        const int n_k32   = n_cols / 32;
        const int n_rt    = n_rows / G15_Q4U_TILE_ROWS;
        const int chunk_max = use_pf_s8 ? Q4U_PF_CHUNK : ((t_cols > 32) ? 64 : 16);
        const float * x_f32 = (const float *) src1->data;
        float * y_f32 = (float *) dst->data;
        ggml_cuda_pool_alloc<char> pool_scratch(ctx.pool());
        size_t pool_cap = 0;
        for (int col0 = 0; col0 < t_cols; col0 += chunk_max) {
            const int tc  = std::min(chunk_max, t_cols - col0);
            const int ncg = (tc + 7) / 8;
            const size_t need = use_pf_s8 ? q4u_scratch_bytes_pf_s8(n_cols, tc)
                                          : q4u_scratch_bytes_inner(n_cols, tc, planes);
            bool hit = false;
            char * ptr = q4u_act_share_get(ctx, src1, n_cols, t_cols, x_ld, col0, tc, planes, use_pf_s8, need, hit);
            if (ptr == nullptr) {
                if (pool_cap < need) {
                    pool_scratch.alloc(need);
                    pool_cap = need;
                }
                ptr = pool_scratch.get();
            }
            if (use_pf_s8) {
                const size_t b_bytes = ((size_t) n_k32 * ncg * 32 * sizeof(uint2) + 255) & ~size_t(255);
                const size_t s_bytes = ((size_t) n_k32 * ncg * 8 * sizeof(float) + 255) & ~size_t(255);
                uint2 * b_q8    = (uint2 *) ptr;
                float * x_scale = (float *) (ptr + b_bytes);
                float * x_sum   = (float *) (ptr + b_bytes + s_bytes);
                if (!hit) {
                    k_q4u_quant_q8_32<<<dim3((n_k32 + 3) / 4, ncg * 8), 128, 0, stream>>>(
                        x_f32 + (int64_t) col0 * x_ld, b_q8, x_scale, x_sum, n_k32, ncg, tc, x_ld);
                }
                if (tc >= 256 && q4u_pf_v7_enabled()) {
                    k_q4u_gemm_u8s8_pf_sa<3, 2, 2, 8, 2><<<dim3((n_rt + 5) / 6, (ncg + 15) / 16), dim3(32, 3, 2), 0, stream>>>(
                        (const uint8_t *) src0->data, b_q8, x_scale, x_sum, y_f32, n_rows, n_units, ncg, t_cols, y_ld, col0);
                } else if (n_rows >= 16384) {
                    k_q4u_gemm_u8s8_pf_dir<4, 2, 8><<<dim3((n_rt + 3) / 4, (ncg + 15) / 16), dim3(32, 4, 2), 0, stream>>>(
                        (const uint8_t *) src0->data, b_q8, x_scale, x_sum, y_f32, n_rows, n_units, ncg, t_cols, y_ld, col0);
                } else {
                    k_q4u_gemm_u8s8_pf_dir<4, 2, 4><<<dim3((n_rt + 3) / 4, (ncg + 7) / 8), dim3(32, 4, 2), 0, stream>>>(
                        (const uint8_t *) src0->data, b_q8, x_scale, x_sum, y_f32, n_rows, n_units, ncg, t_cols, y_ld, col0);
                }
            } else {
                const size_t b_bytes = ((size_t) ncg * n_units * 4 * planes * 32 * sizeof(uint2) + 255) & ~size_t(255);
                const size_t s_bytes = ((size_t) ncg * n_units * 8 * sizeof(float) + 255) & ~size_t(255);
                uint2 * b_frag  = (uint2 *) ptr;
                float * x_scale = (float *) (ptr + b_bytes);
                float * x_sum   = (float *) (ptr + b_bytes + s_bytes);
                const dim3 qgrid(n_units, ncg * 8);
                const dim3 bdim(Q4U_WARP, Q4U_NWARPS);
                const dim3 gdim(n_rows / G15_Q4U_TILE_ROWS, 1);
                if (planes == 4) {
                    if (!hit) {
                        k_q4u_quant_act<4><<<qgrid, 256, 0, stream>>>(x_f32 + (int64_t) col0 * x_ld, b_frag, x_scale, x_sum, n_units, tc, x_ld);
                    }
                    if (ncg <= 2) q4u_dispatch_small_t<4>((const uint8_t *) src0->data, b_frag, x_scale, x_sum, y_f32, n_rows, n_cols, n_units, ncg, t_cols, y_ld, col0, stream);
                    else          k_q4u_gemm_s4_pf<4><<<gdim, bdim, 0, stream>>>((const uint8_t *) src0->data, b_frag, x_scale, x_sum, y_f32, n_rows, n_units, t_cols, y_ld, col0, ncg);
                } else {
                    if (!hit) {
                        k_q4u_quant_act<3><<<qgrid, 256, 0, stream>>>(x_f32 + (int64_t) col0 * x_ld, b_frag, x_scale, x_sum, n_units, tc, x_ld);
                    }
                    if (ncg <= 2) q4u_dispatch_small_t<3>((const uint8_t *) src0->data, b_frag, x_scale, x_sum, y_f32, n_rows, n_cols, n_units, ncg, t_cols, y_ld, col0, stream);
                    else          k_q4u_gemm_s4_pf<3><<<gdim, bdim, 0, stream>>>((const uint8_t *) src0->data, b_frag, x_scale, x_sum, y_f32, n_rows, n_units, t_cols, y_ld, col0, ncg);
                }
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    const size_t scratch_b = g15_q4u_s4_act_scratch_bytes(n_cols, t_cols, planes);
    ggml_cuda_pool_alloc<char> scratch(ctx.pool(), scratch_b);
    g15_q4u_s4_gemm_raw(src0->data, (const float *) src1->data, (float *) dst->data,
                        n_rows, n_cols, t_cols, x_ld, y_ld,
                        planes, 0, scratch.get(), scratch_b, stream);
    return true;
}

// =================================================================================================
// Native 134 B Q4U MMQ prefill kernel (zero-unpack, fused-GLU).
// Evaluates float32 block scales (d * s0, -dmin * m0) per 256-K unit rather than stock MMQ's
// intermediate fp16 scale rounding; set GGML_CUDA_Q4U_MMQ=0 to force unpack + stock Q4_K MMQ.
// Self-contained in this TU so mmq.cuh / mmq-load-tiles.cuh remain untouched.
// =================================================================================================

static constexpr int Q4U_MMQ_SRAM_STRIDE = 2 * MMQ_TILE_NE_K + 4; // 68 ints (68 % 8 == 4 for ldmatrix, 16B aligned)

static __device__ __forceinline__ void q4u_mmq_mma_s8_magic(
        int (&d)[4], const int (&a)[4], const int b0, const int b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int magic = 0x4B400000;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                   "r"(b0), "r"(b1),
                   "r"(magic), "r"(magic), "r"(magic), "r"(magic));
#else
    GGML_UNUSED_VARS(d, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}

template <int J, bool fallback, bool has_fusion>
static __device__ __forceinline__ void q4u_mmq_load_tiles(
        const char * __restrict__ x, const char * __restrict__ x_gate,
        int * __restrict__ x_qs, float2 * __restrict__ x_dm,
        const int rt_base, const int kb0, const int i_max, const int stride) {
#if defined(TURING_MMA_AVAILABLE)
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(GGML_TYPE_Q4_K, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(GGML_TYPE_Q4_K, J, fallback, GGML_PREC_Q8);
    static_assert(I % G15_Q4U_TILE_ROWS == 0, "Q4U MMQ tile height must be a multiple of 16");
    static_assert(!has_fusion || (I % (2 * G15_Q4U_TILE_ROWS) == 0), "Q4U MMQ fused tile height must be a multiple of 32");

    constexpr int ntiles   = I / G15_Q4U_TILE_ROWS;
    constexpr int n_chunks = ntiles * 4;
    constexpr int n_iters  = (n_chunks + nwarps - 1) / nwarps;
    constexpr int n_dm_it  = (ntiles + nwarps - 1) / nwarps;
    const int lane   = threadIdx.x;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int rt_max = fallback ? (rt_base + (i_max >> 4)) : 0;

    auto unpack_s4_pair = [](uint32_t v) -> int2 {
        const uint32_t u = v ^ 0x88888888u;
        const uint32_t e = u & 0x0F0F0F0Fu;
        const uint32_t o = (u >> 4) & 0x0F0F0F0Fu;
        return make_int2((int) __byte_perm(e, o, 0x5140u), (int) __byte_perm(e, o, 0x7362u));
    };

    uint4 p_buf[n_iters];
#pragma unroll
    for (int it = 0; it < n_iters; ++it) {
        const int c = threadIdx.y + it * nwarps;
        if (c < n_chunks) {
            const int ti = c >> 2;
            const int kc = c & 3;
            const uint8_t * base_w;
            int rt_loc;
            if constexpr (has_fusion) {
                base_w = (const uint8_t *) ((ti & 1) ? x_gate : x);
                rt_loc = ti >> 1;
            } else {
                GGML_UNUSED(x_gate);
                base_w = (const uint8_t *) x;
                rt_loc = ti;
            }
            int rt = rt_base + rt_loc;
            if constexpr (fallback) {
                rt = min(rt, rt_max);
            }
            const uint8_t * tile = base_w + ((int64_t) rt * stride + kb0) * G15_Q4U_TILE_BYTES;
            p_buf[it] = __ldg((const uint4 *) (tile + kc * 512 + lane * 16));
        }
    }

    half2  dm_raw_buf[n_dm_it];
    uchar2 sm_buf[n_dm_it];
#pragma unroll
    for (int it = 0; it < n_dm_it; ++it) {
        const int ti = threadIdx.y + it * nwarps;
        if (ti < ntiles && lane < G15_Q4U_TILE_ROWS) {
            const uint8_t * base_w;
            int rt_loc;
            if constexpr (has_fusion) {
                base_w = (const uint8_t *) ((ti & 1) ? x_gate : x);
                rt_loc = ti >> 1;
            } else {
                base_w = (const uint8_t *) x;
                rt_loc = ti;
            }
            int rt = rt_base + rt_loc;
            if constexpr (fallback) {
                rt = min(rt, rt_max);
            }
            const uint8_t * tile = base_w + ((int64_t) rt * stride + kb0) * G15_Q4U_TILE_BYTES;
            dm_raw_buf[it] = __ldg(((const half2  *) (tile + G15_Q4U_DM_OFFSET)) + lane);
            sm_buf[it]     = __ldg(((const uchar2 *) (tile + G15_Q4U_SM_OFFSET)) + lane);
        }
    }

#pragma unroll
    for (int it = 0; it < n_iters; ++it) {
        const int c = threadIdx.y + it * nwarps;
        if (c < n_chunks) {
            const int ti = c >> 2;
            const int kc = c & 3;
            int i_lo, i_hi;
            if constexpr (has_fusion) {
                const int k       = ti >> 1;
                const int is_gate = ti & 1;
                i_lo = k * 32 + is_gate * 8 + g;
                i_hi = i_lo + 16;
            } else {
                i_lo = ti * 16 + g;
                i_hi = i_lo + 8;
            }
            const uint4 p = p_buf[it];
            const int col0 = 16 * kc + 2 * t;
            const int col8 = col0 + 8;
            int * dst_lo = x_qs + i_lo * Q4U_MMQ_SRAM_STRIDE;
            int * dst_hi = x_qs + i_hi * Q4U_MMQ_SRAM_STRIDE;
            *reinterpret_cast<int2 *>(dst_lo + col0) = unpack_s4_pair(p.x);
            *reinterpret_cast<int2 *>(dst_hi + col0) = unpack_s4_pair(p.y);
            *reinterpret_cast<int2 *>(dst_lo + col8) = unpack_s4_pair(p.z);
            *reinterpret_cast<int2 *>(dst_hi + col8) = unpack_s4_pair(p.w);
        }
    }

#pragma unroll
    for (int it = 0; it < n_dm_it; ++it) {
        const int ti = threadIdx.y + it * nwarps;
        if (ti < ntiles && lane < G15_Q4U_TILE_ROWS) {
            const float2 dm_f = __half22float2(dm_raw_buf[it]);
            const float2 dm_eff = make_float2(dm_f.x * float(sm_buf[it].x), -dm_f.y * float(sm_buf[it].y));
            int row_i;
            if constexpr (has_fusion) {
                const int k       = ti >> 1;
                const int is_gate = ti & 1;
                row_i = k * 32 + is_gate * 8 + (lane & 7) + ((lane >> 3) << 4);
            } else {
                row_i = ti * 16 + lane;
            }
            x_dm[row_i] = dm_eff;
        }
    }
#else
    GGML_UNUSED_VARS(x, x_gate, x_qs, x_dm, rt_base, kb0, i_max, stride);
    NO_DEVICE_CODE;
#endif
}

template <int J, bool fallback>
static __device__ __forceinline__ void q4u_mmq_vec_dot(
        const int * __restrict__ x_qs, const float2 * __restrict__ x_dm,
        const int * __restrict__ y, float * __restrict__ sum, const int k00) {
#if defined(TURING_MMA_AVAILABLE)
    typedef ggml_cuda_mma::tile<16, 8, int> tile_A;
    typedef ggml_cuda_mma::tile< 8, 8, int> tile_B;
    typedef ggml_cuda_mma::tile<16, 8, int> tile_C;

    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(GGML_TYPE_Q4_K, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp / tile_C::I;

    y += (threadIdx.y % ntx) * (tile_C::J * MMQ_TILE_Y_K);

    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_dm = (const half2 *) y;

    tile_A A[ntx][MMQ_TILE_NE_K / QI8_1];
    float2 dmA[ntx][tile_C::ne / 2];

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            const int k0 = k00 + k01;
            ggml_cuda_mma::load_ldmatrix(A[n][k01 / QI8_1], x_qs + (i0 + n * tile_A::I) * Q4U_MMQ_SRAM_STRIDE + k0, Q4U_MMQ_SRAM_STRIDE);
        }
#pragma unroll
        for (int l = 0; l < tile_C::ne / 2; ++l) {
            const int i = i0 + n * tile_A::I + tile_C::get_i(2 * l);
            dmA[n][l] = x_dm[i];
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
        float acc_d[ntx][tile_C::ne];
        float sB_sum[tile_C::ne / 2] = {0.0f, 0.0f};

#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            const int ks = k01 / QI8_1;
            tile_B B;
            float2 dsB[tile_C::ne / 2];

            ggml_cuda_mma::load_generic(B, y_qs + j0 * MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);
#pragma unroll
            for (int l = 0; l < tile_C::ne / 2; ++l) {
                const int j = j0 + tile_C::get_j(l);
                dsB[l] = __half22float2(y_dm[j * MMQ_TILE_Y_K + ks]);
                sB_sum[l] += dsB[l].y;
            }
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                int C[4];
                q4u_mmq_mma_s8_magic(C, A[n][ks].x, B.x[0], B.x[1]);
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const float cf = __int_as_float(C[l]) - 12582912.0f;
                    if (k01 == 0) {
                        acc_d[n][l] = cf * dsB[l % 2].x;
                    } else {
                        acc_d[n][l] = fmaf(cf, dsB[l % 2].x, acc_d[n][l]);
                    }
                }
            }
        }

#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                float & dst_s = sum[(j0 / tile_C::J + n) * tile_C::ne + l];
                dst_s = fmaf(dmA[n][l / 2].x, acc_d[n][l], fmaf(dmA[n][l / 2].y, sB_sum[l % 2], dst_s));
            }
        }
    }
#else
    GGML_UNUSED_VARS(x_qs, x_dm, y, sum, k00);
    NO_DEVICE_CODE;
#endif
}

template <int J, int NWARPS>
static __device__ __forceinline__ void q4u_mmq_load_y_async(int * __restrict__ tile_y, const int * __restrict__ by0) {
    constexpr int n_vec4   = (J * MMQ_TILE_Y_K) / 4;
    constexpr int nthreads = NWARPS * 32;
    constexpr int n_full   = n_vec4 / nthreads;
    constexpr int n_rem    = n_vec4 % nthreads;
    const int tid = threadIdx.y * 32 + threadIdx.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(tile_y));
#pragma unroll
    for (int it = 0; it < n_full; ++it) {
        const int v = it * nthreads + tid;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                     "r"(smem_base + (uint32_t) (v * 16)), "l"(by0 + v * 4));
    }
    if constexpr (n_rem > 0) {
        if (tid < n_rem) {
            const int v = n_full * nthreads + tid;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                         "r"(smem_base + (uint32_t) (v * 16)), "l"(by0 + v * 4));
        }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#else
    const uint4 * src4 = reinterpret_cast<const uint4 *>(by0);
    uint4 * dst4 = reinterpret_cast<uint4 *>(tile_y);
#pragma unroll
    for (int v = tid; v < n_vec4; v += nthreads) {
        dst4[v] = src4[v];
    }
#endif
}

template <int J, bool fallback, bool fixup, bool has_fusion>
static __device__ __forceinline__ void q4u_mmq_process_tile(
        const char * __restrict__ x, const char * __restrict__ x_gate, const int rt_base,
        const int * __restrict__ y, const int32_t * __restrict__ ids_dst, float * __restrict__ dst,
        float * __restrict__ tmp_fixup, const ggml_glu_op glu_op, const float glu_limit,
        const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const int tile_x_i_max, const int tile_y_j_sup, const int kb0_start, const int kb0_stop) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(GGML_TYPE_Q4_K, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int qk        = ggml_cuda_type_traits<GGML_TYPE_Q4_K>::qk;
    constexpr int I         = ggml_cuda_mmq_get_I(GGML_TYPE_Q4_K, J, fallback, GGML_PREC_Q8);
    constexpr ggml_cuda_mmq_write_back_t write_back = ggml_cuda_mmq_get_write_back<GGML_TYPE_Q4_K, J, fallback, GGML_PREC_Q8, has_fusion>();

    constexpr int tile_y_stride = GGML_PAD(J * MMQ_TILE_Y_K, nwarps * warp_size);
    extern __shared__ int data_mul_mat_q[];
    int    * tile_y0 = data_mul_mat_q + GGML_PAD(J, 4);
    int    * tile_y1 = tile_y0 + tile_y_stride;
    int    * x_qs    = tile_y1 + tile_y_stride;
    float2 * x_dm    = reinterpret_cast<float2 *>(x_qs + I * Q4U_MMQ_SRAM_STRIDE);

    constexpr int ne_block        = QK8_1_MMQ;
    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(GGML_TYPE_Q4_K, J, fallback, GGML_PREC_Q8);
    constexpr int blocks_per_iter = ITER_K / qk;
    constexpr int sz              = sizeof(block_q8_1_mmq) / sizeof(int);

    float sum[J * I / (nwarps * warp_size)] = {0.0f};

    if (kb0_start < kb0_stop) {
        const int * by_first = y + ncols_y * (kb0_start * qk / ne_block) * sz;
        q4u_mmq_load_y_async<J, nwarps>(tile_y0, by_first);
    }

    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
        const int * by0 = y + ncols_y * (kb0 * qk / ne_block) * sz;
        q4u_mmq_load_tiles<J, fallback, has_fusion>(x, x_gate, x_qs, x_dm, rt_base, kb0, tile_x_i_max, stride_row_x);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
        __syncthreads();

        q4u_mmq_load_y_async<J, nwarps>(tile_y1, by0 + ncols_y * sz);
        q4u_mmq_vec_dot<J, fallback>(x_qs, x_dm, tile_y0, sum, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
        __syncthreads();

        if (kb0 + blocks_per_iter < kb0_stop) {
            q4u_mmq_load_y_async<J, nwarps>(tile_y0, by0 + ncols_y * (2 * sz));
        }
        q4u_mmq_vec_dot<J, fallback>(x_qs, x_dm, tile_y1, sum, MMQ_TILE_NE_K);
        __syncthreads();
    }

    if constexpr (fixup) {
        write_back(sum, ids_dst, tmp_fixup + blockIdx.x * (J * I), nullptr, I, I, J, glu_op, glu_limit, nullptr, nullptr);
    } else {
        write_back(sum, ids_dst, dst, nullptr, stride_col_dst, tile_x_i_max, tile_y_j_sup, glu_op, glu_limit, nullptr, nullptr);
    }
}

template <int J, bool fallback, bool has_fusion>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(GGML_TYPE_Q4_K, J, fallback, GGML_PREC_Q8),
                  ggml_cuda_mmq_get_occupancy(GGML_TYPE_Q4_K, J, fallback, GGML_PREC_Q8))
static __global__ void k_mul_mat_q_q4u(
        const char * __restrict__ x, const char * __restrict__ x_gate, const int * __restrict__ y,
        float * __restrict__ dst, float * __restrict__ tmp_fixup,
        const ggml_glu_op glu_op, const float glu_limit,
        const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const uint3 ntj) {
#if defined(TURING_MMA_AVAILABLE)
    if (ggml_cuda_mmq_get_config(GGML_TYPE_Q4_K, J, fallback, GGML_PREC_Q8).type == GGML_TYPE_COUNT) {
        NO_DEVICE_CODE;
        return;
    }

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(GGML_TYPE_Q4_K, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int qk        = ggml_cuda_type_traits<GGML_TYPE_Q4_K>::qk;
    constexpr int I         = ggml_cuda_mmq_get_I(GGML_TYPE_Q4_K, J, fallback, GGML_PREC_Q8);

    const uint32_t nti = (nrows_x + I - 1) / I;

    extern __shared__ int ids_dst_shared[];
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
        const int j = j0 + threadIdx.y*warp_size + threadIdx.x;
        if (j0 + nwarps*warp_size > J && j >= J) {
            break;
        }
        ids_dst_shared[j] = j;
    }
    __syncthreads();

    if constexpr (has_fusion || !ggml_cuda_mmq_get_stream_k(GGML_TYPE_Q4_K, J, fallback, GGML_PREC_Q8)) {
        constexpr int I_dst = has_fusion ? I/2 : I;
        const int jt = blockIdx.x;
        const int it = blockIdx.y;
        const int col_low  = jt * J;
        const int col_high = min(col_low + J, ncols_dst);
        const int offset_y = col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
        const int64_t offset_dst = (int64_t) jt * J * stride_col_dst + it * I_dst;
        const int tile_x_i_max = nrows_x - it * I_dst - 1;
        const int rt_base = (it * I_dst) >> 4;

        q4u_mmq_process_tile<J, fallback, false, has_fusion>(
            x, x_gate, rt_base, y + offset_y, ids_dst_shared, dst + offset_dst, tmp_fixup,
            glu_op, glu_limit, stride_row_x, ncols_y, stride_col_dst,
            tile_x_i_max, col_high - col_low, 0, blocks_per_ne00.z);
        return;
    }

    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(GGML_TYPE_Q4_K, J, fallback, GGML_PREC_Q8);
    constexpr int blocks_per_iter = ITER_K / qk;

    int kbc      = int64_t(blockIdx.x)     * (ntj.z * nti * blocks_per_ne00.z) / gridDim.x;
    int kbc_stop = int64_t(blockIdx.x + 1) * (ntj.z * nti * blocks_per_ne00.z) / gridDim.x;
    kbc      -= fastmodulo(kbc,      blocks_per_ne00) % blocks_per_iter;
    kbc_stop -= fastmodulo(kbc_stop, blocks_per_ne00) % blocks_per_iter;

    int kb0_start = fastmodulo(kbc, blocks_per_ne00);
    int kb0_stop  = min(blocks_per_ne00.z, uint32_t(kb0_start + kbc_stop - kbc));

    while (kbc < kbc_stop && kb0_stop == int(blocks_per_ne00.z)) {
        const int   tmp  = fastdiv(kbc, blocks_per_ne00);
        const uint2 tmp2 = fast_div_modulo(tmp, ntj);
        const int jt = tmp2.y;
        const int it = tmp2.x;
        const int col_low  = jt * J;
        const int col_high = min(col_low + J, ncols_dst);
        const int offset_y = col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
        const int64_t offset_dst = (int64_t) jt * J * stride_col_dst + it * I;
        const int tile_x_i_max = nrows_x - it * I - 1;
        const int rt_base = (it * I) >> 4;

        q4u_mmq_process_tile<J, fallback, false, false>(
            x, x_gate, rt_base, y + offset_y, ids_dst_shared, dst + offset_dst, tmp_fixup,
            glu_op, glu_limit, stride_row_x, ncols_y, stride_col_dst,
            tile_x_i_max, col_high - col_low, kb0_start, kb0_stop);

        kbc += blocks_per_ne00.z;
        kbc -= fastmodulo(kbc, blocks_per_ne00);
        kb0_start = 0;
        kb0_stop  = min(blocks_per_ne00.z, uint32_t(kbc_stop - kbc));
    }

    if (kbc >= kbc_stop) {
        return;
    }

    const int   tmp  = fastdiv(kbc, blocks_per_ne00);
    const uint2 tmp2 = fast_div_modulo(tmp, ntj);
    const int jt = tmp2.y;
    const int it = tmp2.x;
    const int col_low  = jt * J;
    const int col_high = min(col_low + J, ncols_dst);
    const int offset_y = col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
    const int64_t offset_dst = (int64_t) jt * J * stride_col_dst + it * I;
    const int tile_x_i_max = nrows_x - it * I - 1;
    const int rt_base = (it * I) >> 4;

    q4u_mmq_process_tile<J, fallback, true, false>(
        x, x_gate, rt_base, y + offset_y, ids_dst_shared, dst + offset_dst, tmp_fixup,
        glu_op, glu_limit, stride_row_x, ncols_y, stride_col_dst,
        tile_x_i_max, col_high - col_low, kb0_start, kb0_stop);
#else
    GGML_UNUSED_VARS(x, x_gate, y, dst, tmp_fixup, glu_op, glu_limit, blocks_per_ne00,
                     nrows_x, ncols_dst, stride_row_x, ncols_y, stride_col_dst, ntj);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// Optimized Ampere SM80+ 128x128 2x4 warp-tiled Q4U MMQ kernel (zero-spill, 0-ULP bit-exact):
// - Zero x_qs / zero y_cv: double-buffered cp.async.cg x_raw (71,168 B smem, 2 barriers/unit)
// - Direct uint4 x_raw -> even/odd nibble unpack + B-side byte_perm (halves PRMT count in 2x4)
// - mma.m16n8k32.s8 with zero C + __int2float_rn (avoids FP32 FADD pipe clash) and batched 8x IMMA
// - Supports both Stream-K unfused GEMM and fused gate+up+GLU -> direct block_q8_1_mmq epilogue
// =================================================================================================

static constexpr int Q4U_2X4_TY_BYTES  = 128 * MMQ_TILE_Y_K * (int) sizeof(int); // 18,432 B
static constexpr int Q4U_2X4_XR_BYTES  = 8 * G15_Q4U_TILE_BYTES;                 // 17,152 B
static constexpr int Q4U_2X4_SMEM_BYTES = 2 * Q4U_2X4_TY_BYTES + 2 * Q4U_2X4_XR_BYTES; // 71,168 B
static_assert(Q4U_2X4_SMEM_BYTES == 71168 && Q4U_2X4_SMEM_BYTES <= 101376, "Q4U 2x4 smem fits SM86 99 KiB limit");

static __device__ __forceinline__ float2 q4u_u32_to_half2_f2(uint32_t u) {
    union { uint32_t u; half2 h; } v;
    v.u = u;
    return __half22float2(v.h);
}

static __device__ __forceinline__ int2 q4u_unpack_s4_eo(uint32_t v) {
    const uint32_t u = v ^ 0x88888888u;
    return make_int2((int) (u & 0x0F0F0F0Fu), (int) ((u >> 4) & 0x0F0F0F0Fu));
}

static __device__ __forceinline__ void q4u_mmq_mma_s8_zero(
        int (&c)[4], const int (&a)[4], const int b0, const int b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}

template <bool fixup, bool has_fusion, bool has_q8_out>
static __device__ __forceinline__ void q4u_mmq_process_tile_2x4(
        const char * __restrict__ x, const char * __restrict__ x_gate, const int rt_base,
        const int * __restrict__ y, float * __restrict__ dst, float * __restrict__ tmp_fixup,
        block_q8_1_mmq * __restrict__ y_out,
        const ggml_glu_op glu_op, const float glu_limit, const bool qsum,
        const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const int ncols_dst, const int it, const int col_low, const int tile_y_j_sup,
        const int kb0_start, const int kb0_stop) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int I = 128, J = 128, NTX = 4, NTJ = 4;

    extern __shared__ uint8_t smem_u8[];
    int     * tile_y0 = reinterpret_cast<int *>(smem_u8);
    int     * tile_y1 = reinterpret_cast<int *>(smem_u8 + Q4U_2X4_TY_BYTES);
    uint8_t * x_raw0  = smem_u8 + 2 * Q4U_2X4_TY_BYTES;
    uint8_t * x_raw1  = x_raw0 + Q4U_2X4_XR_BYTES;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wy   = warp >> 2;
    const int wx   = warp & 3;

    const int64_t y_kstride = (int64_t) ncols_y * MMQ_TILE_Y_K;

    auto load_y = [&](int * ty, const int * src) {
        const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(ty));
        constexpr int nvec = (J * MMQ_TILE_Y_K) / 4;
#pragma unroll
        for (int v = tid; v < nvec; v += 256) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                         "r"(sb + (uint32_t)(v * 16)), "l"(src + v * 4));
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    auto load_x_raw = [&](uint8_t * xr, int kb0) {
        const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(xr + warp * G15_Q4U_TILE_BYTES));
        const char * base_w;
        int rt;
        if constexpr (has_fusion) {
            base_w = (warp & 1) ? x_gate : x;
            rt     = rt_base + (warp >> 1);
        } else {
            GGML_UNUSED(x_gate);
            base_w = x;
            rt     = rt_base + warp;
        }
        const uint8_t * tile = reinterpret_cast<const uint8_t *>(base_w) + ((int64_t) rt * stride_row_x + kb0) * G15_Q4U_TILE_BYTES;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                         "r"(sb + (uint32_t)((i * 32 + lane) * 16)), "l"(tile + (i * 32 + lane) * 16));
        }
        if (lane < 6) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                         "r"(sb + (uint32_t)((128 + lane) * 16)), "l"(tile + (128 + lane) * 16));
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float sum[NTJ][NTX][4];
#pragma unroll
    for (int jj = 0; jj < NTJ; ++jj) {
#pragma unroll
        for (int n = 0; n < NTX; ++n) {
            sum[jj][n][0] = 0.0f;
            sum[jj][n][1] = 0.0f;
            sum[jj][n][2] = 0.0f;
            sum[jj][n][3] = 0.0f;
        }
    }

    const int j_base = wx * 32;
    const int rt_w   = wy * NTX;

    auto vdot = [&](const int * ty, const uint8_t * xr, int kc_base, const float2 (&dmA)[NTX][2]) {
        const int * y_qs = ty + 4;
        float db_reg[NTJ][4][2];
        float sB_reg[NTJ][2];
#pragma unroll
        for (int jl = 0; jl < NTJ; ++jl) {
            const int j0 = j_base + jl * 8 + 2 * t;
            const uint4 u0 = *reinterpret_cast<const uint4 *>(ty + j0 * MMQ_TILE_Y_K);
            const uint4 u1 = *reinterpret_cast<const uint4 *>(ty + (j0 + 1) * MMQ_TILE_Y_K);
            const float2 a0 = q4u_u32_to_half2_f2(u0.x);
            const float2 a1 = q4u_u32_to_half2_f2(u0.y);
            const float2 a2 = q4u_u32_to_half2_f2(u0.z);
            const float2 a3 = q4u_u32_to_half2_f2(u0.w);
            const float2 b0 = q4u_u32_to_half2_f2(u1.x);
            const float2 b1 = q4u_u32_to_half2_f2(u1.y);
            const float2 b2 = q4u_u32_to_half2_f2(u1.z);
            const float2 b3 = q4u_u32_to_half2_f2(u1.w);
            db_reg[jl][0][0] = a0.x; db_reg[jl][1][0] = a1.x; db_reg[jl][2][0] = a2.x; db_reg[jl][3][0] = a3.x;
            db_reg[jl][0][1] = b0.x; db_reg[jl][1][1] = b1.x; db_reg[jl][2][1] = b2.x; db_reg[jl][3][1] = b3.x;
            sB_reg[jl][0] = ((a0.y + a1.y) + a2.y) + a3.y;
            sB_reg[jl][1] = ((b0.y + b1.y) + b2.y) + b3.y;
        }

        float acc[NTJ][NTX][4];
#pragma unroll
        for (int kc_l = 0; kc_l < 2; ++kc_l) {
            uint4 P[NTX];
#pragma unroll
            for (int n = 0; n < NTX; ++n) {
                P[n] = *reinterpret_cast<const uint4 *>(xr + (rt_w + n) * G15_Q4U_TILE_BYTES + (kc_base + kc_l) * 512 + lane * 16);
            }
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ks = kc_l * 2 + kh;
                int A[NTX][4];
#pragma unroll
                for (int n = 0; n < NTX; ++n) {
                    const int2 lo = q4u_unpack_s4_eo(kh == 0 ? P[n].x : P[n].z);
                    const int2 hi = q4u_unpack_s4_eo(kh == 0 ? P[n].y : P[n].w);
                    A[n][0] = lo.x;
                    A[n][1] = hi.x;
                    A[n][2] = lo.y;
                    A[n][3] = hi.y;
                }
#pragma unroll
                for (int jl = 0; jl < NTJ; jl += 2) {
                    const int j0 = j_base + jl * 8;
                    const int j1 = j0 + 8;
                    const int2 bv0_raw = *reinterpret_cast<const int2 *>(y_qs + (j0 + g) * MMQ_TILE_Y_K + ks * 8 + 2 * t);
                    const int2 bv1_raw = *reinterpret_cast<const int2 *>(y_qs + (j1 + g) * MMQ_TILE_Y_K + ks * 8 + 2 * t);
                    const int b0e = (int) __byte_perm((uint32_t) bv0_raw.x, (uint32_t) bv0_raw.y, 0x6420u);
                    const int b0o = (int) __byte_perm((uint32_t) bv0_raw.x, (uint32_t) bv0_raw.y, 0x7531u);
                    const int b1e = (int) __byte_perm((uint32_t) bv1_raw.x, (uint32_t) bv1_raw.y, 0x6420u);
                    const int b1o = (int) __byte_perm((uint32_t) bv1_raw.x, (uint32_t) bv1_raw.y, 0x7531u);
                    int C0[NTX][4], C1[NTX][4];
#pragma unroll
                    for (int n = 0; n < NTX; ++n) {
                        q4u_mmq_mma_s8_zero(C0[n], A[n], b0e, b0o);
                    }
#pragma unroll
                    for (int n = 0; n < NTX; ++n) {
                        q4u_mmq_mma_s8_zero(C1[n], A[n], b1e, b1o);
                    }
                    const float db00 = db_reg[jl][ks][0];
                    const float db01 = db_reg[jl][ks][1];
#pragma unroll
                    for (int n = 0; n < NTX; ++n) {
                        const float c0 = __int2float_rn(C0[n][0]);
                        const float c1 = __int2float_rn(C0[n][1]);
                        const float c2 = __int2float_rn(C0[n][2]);
                        const float c3 = __int2float_rn(C0[n][3]);
                        if (ks == 0) {
                            acc[jl][n][0] = c0 * db00;
                            acc[jl][n][1] = c1 * db01;
                            acc[jl][n][2] = c2 * db00;
                            acc[jl][n][3] = c3 * db01;
                        } else {
                            acc[jl][n][0] = fmaf(c0, db00, acc[jl][n][0]);
                            acc[jl][n][1] = fmaf(c1, db01, acc[jl][n][1]);
                            acc[jl][n][2] = fmaf(c2, db00, acc[jl][n][2]);
                            acc[jl][n][3] = fmaf(c3, db01, acc[jl][n][3]);
                        }
                    }
                    const float db10 = db_reg[jl + 1][ks][0];
                    const float db11 = db_reg[jl + 1][ks][1];
#pragma unroll
                    for (int n = 0; n < NTX; ++n) {
                        const float c0 = __int2float_rn(C1[n][0]);
                        const float c1 = __int2float_rn(C1[n][1]);
                        const float c2 = __int2float_rn(C1[n][2]);
                        const float c3 = __int2float_rn(C1[n][3]);
                        if (ks == 0) {
                            acc[jl + 1][n][0] = c0 * db10;
                            acc[jl + 1][n][1] = c1 * db11;
                            acc[jl + 1][n][2] = c2 * db10;
                            acc[jl + 1][n][3] = c3 * db11;
                        } else {
                            acc[jl + 1][n][0] = fmaf(c0, db10, acc[jl + 1][n][0]);
                            acc[jl + 1][n][1] = fmaf(c1, db11, acc[jl + 1][n][1]);
                            acc[jl + 1][n][2] = fmaf(c2, db10, acc[jl + 1][n][2]);
                            acc[jl + 1][n][3] = fmaf(c3, db11, acc[jl + 1][n][3]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int jl = 0; jl < NTJ; ++jl) {
#pragma unroll
            for (int n = 0; n < NTX; ++n) {
                sum[jl][n][0] = fmaf(dmA[n][0].x, acc[jl][n][0], fmaf(dmA[n][0].y, sB_reg[jl][0], sum[jl][n][0]));
                sum[jl][n][1] = fmaf(dmA[n][0].x, acc[jl][n][1], fmaf(dmA[n][0].y, sB_reg[jl][1], sum[jl][n][1]));
                sum[jl][n][2] = fmaf(dmA[n][1].x, acc[jl][n][2], fmaf(dmA[n][1].y, sB_reg[jl][0], sum[jl][n][2]));
                sum[jl][n][3] = fmaf(dmA[n][1].x, acc[jl][n][3], fmaf(dmA[n][1].y, sB_reg[jl][1], sum[jl][n][3]));
            }
        }
    };

    if (kb0_start < kb0_stop) {
        load_y(tile_y0, y + (int64_t)(kb0_start * 2) * y_kstride);
        load_x_raw(x_raw0, kb0_start);
    }

    for (int kb0 = kb0_start; kb0 < kb0_stop; ++kb0) {
        const int step = kb0 - kb0_start;
        uint8_t * xr_cur = (step & 1) ? x_raw1 : x_raw0;
        uint8_t * xr_nxt = (step & 1) ? x_raw0 : x_raw1;

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        const int * by0 = y + (int64_t)(kb0 * 2) * y_kstride;
        load_y(tile_y1, by0 + y_kstride);
        if (kb0 + 1 < kb0_stop) {
            load_x_raw(xr_nxt, kb0 + 1);
        }

        float2 dmA[NTX][2];
#pragma unroll
        for (int n = 0; n < NTX; ++n) {
            const uint8_t * tile = xr_cur + (rt_w + n) * G15_Q4U_TILE_BYTES;
            const float2 dmf0 = __half22float2(reinterpret_cast<const half2 *>(tile + G15_Q4U_DM_OFFSET)[g]);
            const uchar2 sm0  = reinterpret_cast<const uchar2 *>(tile + G15_Q4U_SM_OFFSET)[g];
            const float2 dmf1 = __half22float2(reinterpret_cast<const half2 *>(tile + G15_Q4U_DM_OFFSET)[g + 8]);
            const uchar2 sm1  = reinterpret_cast<const uchar2 *>(tile + G15_Q4U_SM_OFFSET)[g + 8];
            dmA[n][0] = make_float2(dmf0.x * float(sm0.x), -dmf0.y * float(sm0.y));
            dmA[n][1] = make_float2(dmf1.x * float(sm1.x), -dmf1.y * float(sm1.y));
        }

        vdot(tile_y0, xr_cur, 0, dmA);
        if (kb0 + 1 < kb0_stop) {
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        if (kb0 + 1 < kb0_stop) {
            load_y(tile_y0, by0 + 2 * y_kstride);
        }
        vdot(tile_y1, xr_cur, 2, dmA);
    }

    if constexpr (has_fusion) {
        GGML_UNUSED(tmp_fixup);
        const int j_base = wx * 32;
        if constexpr (has_q8_out) {
            __syncthreads();
            float * s_out = reinterpret_cast<float *>(smem_u8); // [128][65] = 33,280 B << 94,976 B
#pragma unroll
            for (int jj = 0; jj < NTJ; ++jj) {
                const int j_lo = j_base + jj * 8 + 2 * t;
                const int j_hi = j_lo + 1;
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    const int n_up   = 2 * kp;
                    const int n_gate = 2 * kp + 1;
                    const int r_lo   = wy * 32 + kp * 16 + g;
                    const int r_hi   = r_lo + 8;
                    s_out[j_lo * 65 + r_lo] = ggml_cuda_op_glu_single(glu_op, sum[jj][n_gate][0], sum[jj][n_up][0], glu_limit);
                    s_out[j_hi * 65 + r_lo] = ggml_cuda_op_glu_single(glu_op, sum[jj][n_gate][1], sum[jj][n_up][1], glu_limit);
                    s_out[j_lo * 65 + r_hi] = ggml_cuda_op_glu_single(glu_op, sum[jj][n_gate][2], sum[jj][n_up][2], glu_limit);
                    s_out[j_hi * 65 + r_hi] = ggml_cuda_op_glu_single(glu_op, sum[jj][n_gate][3], sum[jj][n_up][3], glu_limit);
                }
            }
            __syncthreads();

            const int lane8    = tid & 7;
            const int k_block  = it >> 1;
            const int sub_base = (it & 1) << 1;
            const int n_sb     = tile_y_j_sup * 2;
            for (int sb = tid >> 3; sb < n_sb; sb += 32) {
                const int j       = sb >> 1;
                const int sub_loc = sb & 1;
                const float * p   = s_out + j * 65 + sub_loc * 32 + lane8 * 4;
                const float xf0   = p[0];
                const float xf1   = p[1];
                const float xf2   = p[2];
                const float xf3   = p[3];

                if (dst != nullptr) {
                    float * dp = dst + (int64_t) j * stride_col_dst + sub_loc * 32 + lane8 * 4;
                    dp[0] = xf0;
                    dp[1] = xf1;
                    dp[2] = xf2;
                    dp[3] = xf3;
                }

                float amax = fmaxf(fmaxf(fabsf(xf0), fabsf(xf1)), fmaxf(fabsf(xf2), fabsf(xf3)));
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 32));
                }
                float s = 0.0f;
                if (!qsum) {
                    s = xf0 + xf1 + xf2 + xf3;
#pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        s += __shfl_xor_sync(0xffffffffu, s, off, 32);
                    }
                }
                const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
                char4 q;
                q.x = roundf(xf0 * d_inv);
                q.y = roundf(xf1 * d_inv);
                q.z = roundf(xf2 * d_inv);
                q.w = roundf(xf3 * d_inv);
                const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;
                if (qsum) {
                    int sq = int(q.x) + int(q.y) + int(q.z) + int(q.w);
#pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
                    }
                    s = d * float(sq);
                }

                const int64_t ib = (int64_t) k_block * ncols_dst + (col_low + j);
                const int sub    = sub_base + sub_loc;
                reinterpret_cast<char4 *>(y_out[ib].qs)[sub * 8 + lane8] = q;
                if (lane8 == 0) {
                    y_out[ib].ds4[sub] = make_half2(d, s);
                }
            }
        } else {
            GGML_UNUSED_VARS(y_out, qsum, ncols_dst, it, col_low);
#pragma unroll
            for (int jj = 0; jj < NTJ; ++jj) {
                const int j_lo = j_base + jj * 8 + 2 * t;
                const int j_hi = j_lo + 1;
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    const int n_up   = 2 * kp;
                    const int n_gate = 2 * kp + 1;
                    const int r_lo   = wy * 32 + kp * 16 + g;
                    const int r_hi   = r_lo + 8;
                    if (j_lo < tile_y_j_sup) {
                        dst[(int64_t) j_lo * stride_col_dst + r_lo] = ggml_cuda_op_glu_single(glu_op, sum[jj][n_gate][0], sum[jj][n_up][0], glu_limit);
                        dst[(int64_t) j_lo * stride_col_dst + r_hi] = ggml_cuda_op_glu_single(glu_op, sum[jj][n_gate][2], sum[jj][n_up][2], glu_limit);
                    }
                    if (j_hi < tile_y_j_sup) {
                        dst[(int64_t) j_hi * stride_col_dst + r_lo] = ggml_cuda_op_glu_single(glu_op, sum[jj][n_gate][1], sum[jj][n_up][1], glu_limit);
                        dst[(int64_t) j_hi * stride_col_dst + r_hi] = ggml_cuda_op_glu_single(glu_op, sum[jj][n_gate][3], sum[jj][n_up][3], glu_limit);
                    }
                }
            }
        }
    } else {
        GGML_UNUSED_VARS(y_out, glu_op, glu_limit, qsum, ncols_dst, it, col_low);
        float * d_tile = fixup ? (tmp_fixup + (int64_t) blockIdx.x * (J * I)) : dst;
        const int d_stride = fixup ? I : stride_col_dst;
        const int j_sup    = fixup ? J : tile_y_j_sup;
        const int i0       = wy * 64;
        const int j_base   = wx * 32;
#pragma unroll
        for (int jj = 0; jj < NTJ; ++jj) {
            const int j_lo = j_base + jj * 8 + 2 * t;
            const int j_hi = j_lo + 1;
#pragma unroll
            for (int n = 0; n < NTX; ++n) {
                const int r_lo = i0 + n * 16 + g;
                const int r_hi = r_lo + 8;
                if (fixup || j_lo < j_sup) {
                    d_tile[(int64_t) j_lo * d_stride + r_lo] = sum[jj][n][0];
                    d_tile[(int64_t) j_lo * d_stride + r_hi] = sum[jj][n][2];
                }
                if (fixup || j_hi < j_sup) {
                    d_tile[(int64_t) j_hi * d_stride + r_lo] = sum[jj][n][1];
                    d_tile[(int64_t) j_hi * d_stride + r_hi] = sum[jj][n][3];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, x_gate, rt_base, y, dst, tmp_fixup, y_out, glu_op, glu_limit, qsum,
                     stride_row_x, ncols_y, stride_col_dst, ncols_dst, it, col_low, tile_y_j_sup, kb0_start, kb0_stop);
    NO_DEVICE_CODE;
#endif
}

template <bool has_fusion, bool has_q8_out>
__launch_bounds__(256, 1)
static __global__ void k_mul_mat_q_q4u_2x4(
        const char * __restrict__ x, const char * __restrict__ x_gate, const int * __restrict__ y,
        float * __restrict__ dst, float * __restrict__ tmp_fixup, block_q8_1_mmq * __restrict__ y_out,
        const ggml_glu_op glu_op, const float glu_limit, const bool qsum,
        const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const uint3 ntj) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int I = 128, J = 128;
    if constexpr (has_fusion) {
        constexpr int I_dst = 64;
        constexpr int GRP   = 8;
        const int gx = gridDim.x;
        const int gy = gridDim.y;
        const int linear = blockIdx.y * gx + blockIdx.x;
        const int blocks_per_grp = gy * GRP;
        const int grp_id = linear / blocks_per_grp;
        const int rem    = linear - grp_id * blocks_per_grp;
        const int first_x = grp_id * GRP;
        const int grp_w  = min(GRP, gx - first_x);
        const int it     = rem / grp_w;
        const int jt     = first_x + (rem - it * grp_w);
        const int col_low  = jt * J;
        const int col_high = min(col_low + J, ncols_dst);
        const int64_t offset_y = (int64_t) col_low * MMQ_TILE_Y_K;
        float * dst_tile = (dst != nullptr) ? (dst + (int64_t) col_low * stride_col_dst + it * I_dst) : nullptr;
        const int rt_base  = (it * I_dst) >> 4;
        q4u_mmq_process_tile_2x4<false, true, has_q8_out>(
            x, x_gate, rt_base, y + offset_y, dst_tile, nullptr, y_out,
            glu_op, glu_limit, qsum, stride_row_x, ncols_y, stride_col_dst,
            ncols_dst, it, col_low, col_high - col_low, 0, (int) blocks_per_ne00.z);
        return;
    }

    const uint32_t nti = (nrows_x + I - 1) / I;
    int kbc      = int64_t(blockIdx.x)     * (ntj.z * nti * blocks_per_ne00.z) / gridDim.x;
    int kbc_stop = int64_t(blockIdx.x + 1) * (ntj.z * nti * blocks_per_ne00.z) / gridDim.x;

    int kb0_start = fastmodulo(kbc, blocks_per_ne00);
    int kb0_stop  = min(blocks_per_ne00.z, uint32_t(kb0_start + kbc_stop - kbc));

    while (kbc < kbc_stop && kb0_stop == int(blocks_per_ne00.z)) {
        const int   tmp  = fastdiv(kbc, blocks_per_ne00);
        const uint2 tmp2 = fast_div_modulo(tmp, ntj);
        const int jt = tmp2.y;
        const int it = tmp2.x;
        const int col_low  = jt * J;
        const int col_high = min(col_low + J, ncols_dst);
        const int64_t offset_y   = (int64_t) col_low * MMQ_TILE_Y_K;
        const int64_t offset_dst = (int64_t) col_low * stride_col_dst + it * I;
        const int rt_base = (it * I) >> 4;

        q4u_mmq_process_tile_2x4<false, false, false>(
            x, nullptr, rt_base, y + offset_y, dst + offset_dst, tmp_fixup, nullptr,
            glu_op, glu_limit, false, stride_row_x, ncols_y, stride_col_dst,
            ncols_dst, it, col_low, col_high - col_low, kb0_start, kb0_stop);
        __syncthreads();

        kbc += blocks_per_ne00.z;
        kbc -= fastmodulo(kbc, blocks_per_ne00);
        kb0_start = 0;
        kb0_stop  = min(blocks_per_ne00.z, uint32_t(kbc_stop - kbc));
    }

    if (kbc >= kbc_stop) {
        return;
    }

    const int   tmp  = fastdiv(kbc, blocks_per_ne00);
    const uint2 tmp2 = fast_div_modulo(tmp, ntj);
    const int jt = tmp2.y;
    const int it = tmp2.x;
    const int col_low  = jt * J;
    const int col_high = min(col_low + J, ncols_dst);
    const int64_t offset_y   = (int64_t) col_low * MMQ_TILE_Y_K;
    const int64_t offset_dst = (int64_t) col_low * stride_col_dst + it * I;
    const int rt_base = (it * I) >> 4;

    q4u_mmq_process_tile_2x4<true, false, false>(
        x, nullptr, rt_base, y + offset_y, dst + offset_dst, tmp_fixup, nullptr,
        glu_op, glu_limit, false, stride_row_x, ncols_y, stride_col_dst,
        ncols_dst, it, col_low, col_high - col_low, kb0_start, kb0_stop);
#else
    GGML_UNUSED_VARS(x, x_gate, y, dst, tmp_fixup, y_out, glu_op, glu_limit, qsum,
                     blocks_per_ne00, nrows_x, ncols_dst, stride_row_x, ncols_y, stride_col_dst, ntj);
    NO_DEVICE_CODE;
#endif
}

template <int J, bool fallback, bool has_fusion>
static void launch_mul_mat_q_q4u(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    const int id        = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[id].cc;
    const int nsm       = ggml_cuda_info().devices[id].nsm;
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const size_t smpbo  = ggml_cuda_info().devices[id].smpbo;

    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(GGML_TYPE_Q4_K, J, fallback, cc, GGML_PREC_Q8);
    GGML_ASSERT(config.nthreads % warp_size == 0);
    const int nwarps        = config.nthreads / warp_size;
    const int tile_y_stride = GGML_PAD(J * MMQ_TILE_Y_K, config.nthreads);
    const int nbytes_shared = (GGML_PAD(J, 4) + 2 * tile_y_stride + config.I * Q4U_MMQ_SRAM_STRIDE) * (int) sizeof(int) +
                              config.I * (int) sizeof(float2);
    const dim3 block_dims(warp_size, nwarps, 1);

    const int I_dst = has_fusion ? config.I / 2 : config.I;
    const int nti   = (args.nrows_x + I_dst - 1) / I_dst;
    const uint3 blocks_per_ne00_fd = init_fastdiv_values(args.ncols_x / ggml_cuda_type_traits<GGML_TYPE_Q4_K>::qk);
    const uint3 ntj_fd             = init_fastdiv_values(args.ntj);

    static const bool use_2x4_env = q4u_env_int("GGML_CUDA_Q4U_MMQ_2X4", 1) != 0;
    const bool use_2x4 = (J == 128 && !fallback && !has_fusion && use_2x4_env &&
                          GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE &&
                          smpbo >= (size_t) Q4U_2X4_SMEM_BYTES && config.stream_k);

    if (!use_2x4) {
        CUDA_SET_SHARED_MEMORY_LIMIT((k_mul_mat_q_q4u<J, false, has_fusion>), nbytes_shared);
        if constexpr (!has_fusion) {
            CUDA_SET_SHARED_MEMORY_LIMIT((k_mul_mat_q_q4u<J, true, false>), nbytes_shared);
        }
    }

    if (has_fusion || !config.stream_k) {
        GGML_ASSERT(nti <= 65535);
        const dim3 block_nums_xy(args.ntj, nti, 1);
        k_mul_mat_q_q4u<J, fallback, has_fusion><<<block_nums_xy, block_dims, nbytes_shared, stream>>>(
            args.x, (const char *) args.fusion.gate, args.y, args.dst, nullptr,
            args.fusion.glu_op, args.fusion.glu_limit,
            blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst, ntj_fd);
        return;
    }

    const int ntiles_dst = args.ntj * nti;
    const int tiles_nwaves = (ntiles_dst + nsm - 1) / nsm;
    const int tiles_efficiency_percent = 100 * ntiles_dst / (nsm * tiles_nwaves);
    const int nwork = ntiles_dst * ((args.ncols_x + config.K_vram - 1) / config.K_vram);
    const bool grid_v063 = !ggml_cuda_mmq_sk_upstream();
    int nblocks_stream_k = (GGML_CUDA_CC_IS_NVIDIA(cc) && tiles_efficiency_percent >= 90) ? ntiles_dst :
        (grid_v063 ? nsm : std::min(nsm, nwork));
    const int sk_max_cols = ggml_cuda_mmq_sk_48_enabled() && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE ? 48 : 32;
    if (const int min_iters = ggml_cuda_mmq_sk_min_iters(); min_iters > 0 && nblocks_stream_k != ntiles_dst && ntiles_dst < nsm &&
            args.ncols_max > 8 && args.ncols_max <= sk_max_cols) {
        const int64_t iters_total = (int64_t) ntiles_dst * (args.ncols_x / config.K_vram);
        nblocks_stream_k = (int) std::max<int64_t>(ntiles_dst, std::min<int64_t>(nblocks_stream_k, iters_total / min_iters));
    }
    const dim3 block_nums_stream_k(nblocks_stream_k, 1, 1);
    const bool fixup_needed = ntiles_dst % block_nums_stream_k.x != 0;

    ggml_cuda_pool & pool = ctx.pool(id);
    ggml_cuda_pool_alloc<float> tmp_fixup(pool);
    if (fixup_needed) {
        tmp_fixup.alloc(block_nums_stream_k.x * config.J * config.I);
    }

    if constexpr (J == 128 && !fallback && !has_fusion) {
        if (use_2x4) {
            CUDA_SET_SHARED_MEMORY_LIMIT((k_mul_mat_q_q4u_2x4<false, false>), Q4U_2X4_SMEM_BYTES);
            k_mul_mat_q_q4u_2x4<false, false><<<block_nums_stream_k, dim3(32, 8, 1), Q4U_2X4_SMEM_BYTES, stream>>>(
                args.x, nullptr, args.y, args.dst, tmp_fixup.ptr, nullptr,
                args.fusion.glu_op, args.fusion.glu_limit, false,
                blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst, ntj_fd);
        } else {
            k_mul_mat_q_q4u<J, fallback, false><<<block_nums_stream_k, block_dims, nbytes_shared, stream>>>(
                args.x, nullptr, args.y, args.dst, tmp_fixup.ptr,
                args.fusion.glu_op, args.fusion.glu_limit,
                blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst, ntj_fd);
        }
    } else {
        k_mul_mat_q_q4u<J, fallback, false><<<block_nums_stream_k, block_dims, nbytes_shared, stream>>>(
            args.x, nullptr, args.y, args.dst, tmp_fixup.ptr,
            args.fusion.glu_op, args.fusion.glu_limit,
            blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst, ntj_fd);
    }

    if (!fixup_needed) {
        return;
    }

    CUDA_CHECK(cudaGetLastError());
    const uint3 one_fd = init_fastdiv_values(1);
    const dim3 block_nums_fixup(block_nums_stream_k.x, config.I / warp_size, 1);
    const dim3 block_dims_fixup(block_dims.x, block_dims.y / 2, block_dims.z);
    mul_mat_q_stream_k_fixup<GGML_TYPE_Q4_K, J, fallback, GGML_PREC_Q8><<<block_nums_fixup, block_dims_fixup, 0, stream>>>(
        nullptr, nullptr, args.dst, tmp_fixup.ptr, blocks_per_ne00_fd, args.nrows_x, args.ncols_dst,
        args.nrows_dst, one_fd, 0, one_fd, 0, ntj_fd);
}

template <bool fallback, bool has_fusion>
static void mul_mat_q_q4u_switch_J(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    switch (args.J_best) {
        case   8: launch_mul_mat_q_q4u<  8, fallback, has_fusion>(ctx, args, stream); break;
        case  16: launch_mul_mat_q_q4u< 16, fallback, has_fusion>(ctx, args, stream); break;
        case  24: launch_mul_mat_q_q4u< 24, fallback, has_fusion>(ctx, args, stream); break;
        case  32: launch_mul_mat_q_q4u< 32, fallback, has_fusion>(ctx, args, stream); break;
        case  40: launch_mul_mat_q_q4u< 40, fallback, has_fusion>(ctx, args, stream); break;
        case  48: launch_mul_mat_q_q4u< 48, fallback, has_fusion>(ctx, args, stream); break;
        case  56: launch_mul_mat_q_q4u< 56, fallback, has_fusion>(ctx, args, stream); break;
        case  64: launch_mul_mat_q_q4u< 64, fallback, has_fusion>(ctx, args, stream); break;
        case  72: launch_mul_mat_q_q4u< 72, fallback, has_fusion>(ctx, args, stream); break;
        case  80: launch_mul_mat_q_q4u< 80, fallback, has_fusion>(ctx, args, stream); break;
        case  88: launch_mul_mat_q_q4u< 88, fallback, has_fusion>(ctx, args, stream); break;
        case  96: launch_mul_mat_q_q4u< 96, fallback, has_fusion>(ctx, args, stream); break;
        case 104: launch_mul_mat_q_q4u<104, fallback, has_fusion>(ctx, args, stream); break;
        case 112: launch_mul_mat_q_q4u<112, fallback, has_fusion>(ctx, args, stream); break;
        case 120: launch_mul_mat_q_q4u<120, fallback, has_fusion>(ctx, args, stream); break;
        case 128: launch_mul_mat_q_q4u<128, fallback, has_fusion>(ctx, args, stream); break;
        default:  GGML_ABORT("Q4U MMQ: invalid J_best=%d", args.J_best);
    }
}

void ggml_cuda_mul_mat_q_q4u(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    GGML_ASSERT(!args.fusion.x_bias && !args.fusion.x_scale && !args.fusion.gate_bias && !args.fusion.gate_scale);
    if (ggml_cuda_mmq_needs_fallback(args.nrows_x)) {
        GGML_ASSERT(!args.fusion.gate);
        mul_mat_q_q4u_switch_J<true, false>(ctx, args, stream);
    } else if (args.fusion.gate) {
        mul_mat_q_q4u_switch_J<false, true>(ctx, args, stream);
    } else {
        mul_mat_q_q4u_switch_J<false, false>(ctx, args, stream);
    }
}

bool g15_q4u_s4_prefill_glu_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int prod_idx,
                                const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu,
                                bool allow_skip_f32) {
    static const bool on = q4u_env_int("GGML_CUDA_Q4U_PF_GLU", 1) != 0;
    if (!on || !g15_q4u_s4_mmq_enabled() || !up || !gate || !glu) {
        return false;
    }
    const ggml_tensor * src0     = up->src[0];
    const ggml_tensor * src_gate = gate->src[0];
    const ggml_tensor * src1     = up->src[1];
    if (!src0 || !src_gate || !src1) {
        return false;
    }
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }
    if (ggml_prec_get_src(up, 1) == GGML_PREC_F32 || ggml_prec_get_src(gate, 1) == GGML_PREC_F32) {
        return false;
    }
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || cc >= GGML_CUDA_CC_HOPPER ||
            smpbo < (size_t) Q4U_2X4_SMEM_BYTES) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            glu->ne[2] != 1 || glu->ne[3] != 1) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) ||
            glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu)) {
        return false;
    }
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    if (ne00 != ne10 || ne11 < 128 || ne01 < 128 || (ne01 % 128) != 0 || ne00 < 256 || (ne00 % 256) != 0) {
        return false;
    }
    if (!g15_q4u_s4_pf_stock_takes(src0, (int) ne11) || !g15_q4u_s4_pf_stock_takes(src_gate, (int) ne11)) {
        return false;
    }
    if ((int64_t) (src1->nb[1] / sizeof(float)) != ne10) {
        return false;
    }

    const int nti = (int) (ne01 / 64);
    const int ntj = (int) ((ne11 + 127) / 128);
    if (nti > 65535) {
        return false;
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t src1_load_chunk = 256 * sizeof(int);
    const size_t src1_q8_1_pad   = ((128 * sizeof(block_q8_1_mmq) + src1_load_chunk - 1) / src1_load_chunk) * src1_load_chunk;
    const size_t nbytes_q8_1     = (size_t) ne11 * (size_t) (ne10_padded / QK8_1_MMQ) * sizeof(block_q8_1_mmq) + src1_q8_1_pad;

    // Reserve output cache slot BEFORE taking/clearing src1's input slot so pf_reserve never hands back src1's live buffer.
    bool write_f32 = true;
    void * vy_out  = nullptr;
    const bool emit_q8 = ggml_cuda_prefill_mmq_glu_epi_reserve(
        ctx, cgraph, prod_idx, glu, (int) MMQ_Q8_1_DS_LAYOUT_DS4, write_f32, vy_out, allow_skip_f32);

    cudaStream_t stream = ctx.stream();
    const char * prequantized = nullptr;
    ggml_cuda_prefill_mmq_take_n(ctx, src1, ne11, (int) ne10, ne10_padded, (int) MMQ_Q8_1_DS_LAYOUT_DS4, false, prequantized, /*consume_uses=*/2);
    GGML_ASSERT(!emit_q8 || vy_out != prequantized);

    char * pf_q8_dst = nullptr;
    if (prequantized == nullptr) {
        const int pf_rc = ggml_cuda_pf_act_acquire(
            ctx, GGML_CUDA_PF_ACT_MMQ_DENSE, (int) MMQ_Q8_1_DS_LAYOUT_DS4,
            src1->data, (size_t) ne11 * (size_t) ne10 * sizeof(float),
            ne11, (int) ne10, ne10_padded, nbytes_q8_1, 0, pf_q8_dst);
        if (pf_rc == 1) {
            prequantized = pf_q8_dst;
        }
    }

    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    if (prequantized == nullptr && pf_q8_dst == nullptr) {
        src1_q8_1.alloc(nbytes_q8_1);
    }
    const char * y_ptr = prequantized != nullptr ? prequantized : (pf_q8_dst != nullptr ? pf_q8_dst : src1_q8_1.ptr);
    if (prequantized == nullptr) {
        ggml_cuda_prefill_assert_not_skipped(ctx, src1);
        char * q8_write = pf_q8_dst != nullptr ? pf_q8_dst : src1_q8_1.ptr;
        const int64_t s11 = src1->nb[1] / sizeof(float);
        const int64_t s12 = src1->nb[2] / sizeof(float);
        const int64_t s13 = src1->nb[3] / sizeof(float);
        quantize_mmq_q8_1_cuda((const float *) src1->data, nullptr, q8_write, GGML_TYPE_Q4_K,
                               ne10, s11, s12, s13, ne10_padded, ne11, 1, 1, stream, false);
        CUDA_CHECK(cudaGetLastError());
    }
    const uint3 blocks_per_ne00_fd = init_fastdiv_values((int) (ne00 / ggml_cuda_type_traits<GGML_TYPE_Q4_K>::qk));
    const uint3 ntj_fd             = init_fastdiv_values(ntj);
    const int stride_row_x         = (int) (src0->nb[1] / sizeof(block_q4_K));
    const int stride_col_dst       = (int) (glu->nb[1] / sizeof(float));
    const ggml_glu_op glu_op       = ggml_get_glu_op(glu);
    const float glu_limit          = ggml_get_op_params_f32(glu, 3);
    float * dst_ptr                = write_f32 ? (float *) glu->data : nullptr;

    const dim3 block_nums_xy(ntj, nti, 1);
    const dim3 block_dims(32, 8, 1);
    if (emit_q8) {
        CUDA_SET_SHARED_MEMORY_LIMIT((k_mul_mat_q_q4u_2x4<true, true>), Q4U_2X4_SMEM_BYTES);
        k_mul_mat_q_q4u_2x4<true, true><<<block_nums_xy, block_dims, Q4U_2X4_SMEM_BYTES, stream>>>(
            (const char *) src0->data, (const char *) src_gate->data, (const int *) y_ptr,
            dst_ptr, nullptr, (block_q8_1_mmq *) vy_out,
            glu_op, glu_limit, ggml_cuda_mmq_qsum(),
            blocks_per_ne00_fd, (int) ne01, (int) ne11, stride_row_x, (int) ne11, stride_col_dst, ntj_fd);
        ctx.fusion_stats.prefill_glu_actq++;
    } else {
        CUDA_SET_SHARED_MEMORY_LIMIT((k_mul_mat_q_q4u_2x4<true, false>), Q4U_2X4_SMEM_BYTES);
        k_mul_mat_q_q4u_2x4<true, false><<<block_nums_xy, block_dims, Q4U_2X4_SMEM_BYTES, stream>>>(
            (const char *) src0->data, (const char *) src_gate->data, (const int *) y_ptr,
            (float *) glu->data, nullptr, nullptr,
            glu_op, glu_limit, false,
            blocks_per_ne00_fd, (int) ne01, (int) ne11, stride_row_x, (int) ne11, stride_col_dst, ntj_fd);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#else

bool g15_q4u_s4_enabled() { return false; }
int  g15_q4u_s4_planes() { return 4; }
bool g15_q4u_s4_active() { return false; }
bool g15_q4u_s4_touches(const ggml_tensor *) { return false; }
void g15_q4u_s4_on_buffer_clear(ggml_backend_buffer_t) {}
void g15_q4u_s4_on_buffer_free(ggml_backend_buffer_t) {}
bool g15_q4u_s4_try_mul_mat(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }
int  g15_q4u_s4_check_and_pack_raw(const void *, void *, int, int, cudaStream_t) { return -1; }
void g15_q4u_s4_unpack_raw(const void *, void *, int, int, cudaStream_t) {}
void g15_q4u_s4_gemm_raw(const void *, const float *, float *, int, int, int, int, int, int, int, void *, size_t, cudaStream_t) {}
size_t g15_q4u_s4_act_scratch_bytes(int, int, int) { return 0; }
bool   g15_q4u_s4_compact_candidate(int, const ggml_tensor *) { return false; }
size_t g15_q4u_s4_compact_bytes(const ggml_tensor *) { return 0; }
bool   g15_q4u_s4_compact_upload(ggml_backend_buffer_t, int, ggml_tensor *, const void *, size_t, size_t, cudaStream_t) { return false; }
bool   g15_q4u_s4_is_packed(const ggml_tensor *) { return false; }
bool   g15_q4u_s4_is_compact(const ggml_tensor *) { return false; }
void   g15_q4u_s4_log_compact_summary() {}
void   g15_q4u_s4_unpack_q4k(const ggml_tensor *, void *, cudaStream_t) {}
bool   g15_q4u_s4_mmq_enabled() { return false; }
bool   g15_q4u_s4_weight_eligible(const ggml_tensor *) { return false; }
void   ggml_cuda_mul_mat_q_q4u(ggml_backend_cuda_context &, const mmq_args &, cudaStream_t) {}
bool   g15_q4u_s4_pf_stock_takes(const ggml_tensor *, int) { return false; }
bool   g15_q4u_s4_prefill_glu_try(ggml_backend_cuda_context &, const ggml_cgraph *, int, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, bool) { return false; }

#endif
