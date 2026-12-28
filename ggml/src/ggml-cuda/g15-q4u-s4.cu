#include "g15-q4u-s4.cuh"
#include "g15-q4u-igemm.cuh"
#include "g15-u4v.cuh"
#include "cp-async.cuh"
#include "ctx-release.cuh"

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
static std::map<const ggml_backend_cuda_context *, q4u_act_state> & g_q4u_act_cache = *new std::map<const ggml_backend_cuda_context *, q4u_act_state>; // never destroyed, see ctx-release.cuh
static std::atomic_flag                                            g_q4u_act_logged = ATOMIC_FLAG_INIT;

static void q4u_act_ctx_free(const void * ctx) {
    std::lock_guard<std::mutex> lk(g_q4u_act_mu);
    const auto it = g_q4u_act_cache.find(static_cast<const ggml_backend_cuda_context *>(ctx));
    if (it == g_q4u_act_cache.end()) {
        return;
    }
    for (const q4u_act_entry & e : it->second.entries) {
        cudaFree(e.ptr);
    }
    for (const auto & p : it->second.retired) {
        cudaFree(p.first);
    }
    g_q4u_act_cache.erase(it);
}
static const ggml_cuda_ctx_release g_q4u_act_release(q4u_act_ctx_free);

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
        // the tile keeps half(d * s0): only exact products keep the weights bit for bit
        const float dsc = __low2float(blocks[i].dm) * float(s0);
        if (!ok || __half2float(__float2half_rn(dsc)) != dsc) {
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
                acc[m][cg][0] += xs0 * (float(ct0) * dm0.x + xm0 * z0);
                acc[m][cg][1] += xs1 * (float(ct1) * dm0.x + xm1 * z0);
                acc[m][cg][2] += xs0 * (float(ct2) * dm1.x + xm0 * z1);
                acc[m][cg][3] += xs1 * (float(ct3) * dm1.x + xm1 * z1);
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
                const half2 * dp = (const half2 *) (tile + G15_Q4U_DM_OFFSET);
                const uint8_t * mp = tile + G15_Q4U_M_OFFSET;
                const float2 d0 = __half22float2(dp[g]);
                const float2 d1 = __half22float2(dp[g + 8]);
                dm0_x[m] = d0.x; dm1_x[m] = d1.x;
                dm_m0[m] = d0.y * float(mp[g]); dm_m1[m] = d1.y * float(mp[g + 8]);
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
            const half2 * dm_ptr = (const half2 *) (tile + G15_Q4U_DM_OFFSET);
            const uint8_t * m_ptr = tile + G15_Q4U_M_OFFSET;
            dm0 = __half22float2(dm_ptr[g]);
            dm1 = __half22float2(dm_ptr[g + 8]);
            dm_m0 = dm0.y * float(m_ptr[g]);
            dm_m1 = dm1.y * float(m_ptr[g + 8]);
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

// [Q4U-COMPACT] inverse of k_q4u_pack_tiles: one packed 16-row tile back to 16 Q4_K blocks with sub-block scales 1 and
// mins m0 (the uniform-G256 form the pack accepted). Values are the ones the s4 kernels read: d' = the stored
// half(d * s0), dmin unchanged, so the stock Q4_K kernels see the same weights as the packed path.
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
        const half2   dm = ((const half2 *) (tile + G15_Q4U_DM_OFFSET))[tid];
        const uint32_t m0 = tile[G15_Q4U_M_OFFSET + tid] & 63u;
        br->dm = dm;
        // 6-bit scales: sc[0..7] = 1, m[0..7] = m0 (the inverse of q4u_unpack_scales)
        const uint8_t s_lo  = 1u;
        const uint8_t m_lo  = (uint8_t) (m0 | ((m0 >> 4) << 6));
        const uint8_t s_hi  = (uint8_t) (1u | ((m0 & 0x0Fu) << 4));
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
// [Q4U-COMPACT] LLAMA_G15_Q4U_S4_COMPACT=1 (with LLAMA_G15_Q4U_S4=1, default off): eligible Q4_K weights get a 133 B/block
// allocation and are packed while they upload, so the 144 B original is never resident. The lazy path packs in place
// inside the 144 B allocation, which keeps 11 B/block of dead space (about 1.06 GiB on a 30B dense model) and briefly
// allocates a second copy of each tensor. Eligibility is decided from the tensor alone (alloc size and upload must agree).
// A file whose Q4_K scales are not uniform per 256 aborts at load with a message: unset the switch for such files.
// ---------------------------------------------------------------------------------------------------------------------
static bool q4u_compact_env() {
    static const bool on = g15_q4u_s4_enabled() && q4u_env_int("LLAMA_G15_Q4U_S4_COMPACT", 0) != 0;
    return on;
}

bool g15_q4u_s4_compact_candidate(int device, const ggml_tensor * t) {
    if (!q4u_compact_env() || t == nullptr) {
        return false;
    }
    if (t->type != GGML_TYPE_Q4_K || t->op != GGML_OP_NONE || t->view_src != nullptr) {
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

bool g15_q4u_s4_prompt_copy(const ggml_tensor * t, const int64_t n) {
    return n <= INT_MAX && g15_q4u_s4_is_packed(t) && q4u_pf_stock_wants(t, (int) n);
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
        const uint64_t saved = g_q4u_bytes_saved.fetch_add((uint64_t) n_rows * n_units * 11u, std::memory_order_relaxed) + (uint64_t) n_rows * n_units * 11u;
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

#else

bool g15_q4u_s4_enabled() { return false; }
int  g15_q4u_s4_planes() { return 4; }
bool g15_q4u_s4_active() { return false; }
bool g15_q4u_s4_touches(const ggml_tensor *) { return false; }
void g15_q4u_s4_on_buffer_clear(ggml_backend_buffer_t) {}
void g15_q4u_s4_on_buffer_free(ggml_backend_buffer_t) {}
bool g15_q4u_s4_try_mul_mat(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }
int  g15_q4u_s4_check_and_pack_raw(const void *, void *, int, int, cudaStream_t) { return -1; }
void g15_q4u_s4_gemm_raw(const void *, const float *, float *, int, int, int, int, int, int, int, void *, size_t, cudaStream_t) {}
size_t g15_q4u_s4_act_scratch_bytes(int, int, int) { return 0; }
bool   g15_q4u_s4_compact_candidate(int, const ggml_tensor *) { return false; }
size_t g15_q4u_s4_compact_bytes(const ggml_tensor *) { return 0; }
bool   g15_q4u_s4_compact_upload(ggml_backend_buffer_t, int, ggml_tensor *, const void *, size_t, size_t, cudaStream_t) { return false; }
bool   g15_q4u_s4_is_packed(const ggml_tensor *) { return false; }
bool   g15_q4u_s4_prompt_copy(const ggml_tensor *, int64_t) { return false; }
bool   g15_q4u_s4_is_compact(const ggml_tensor *) { return false; }
void   g15_q4u_s4_log_compact_summary() {}
void   g15_q4u_s4_unpack_q4k(const ggml_tensor *, void *, cudaStream_t) {}

#endif
