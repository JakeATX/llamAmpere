// [Q4-ROUTER-UNION] 1-launch fused router GEMM + top-8 + unique-expert union deduplication.

#include "router-union.cuh"
#include "topk-moe-device.cuh"
#include "ggml-impl.h"

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace {

std::atomic<int64_t> g_ru_launch_count{0};

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

constexpr int RU_MMVF_BLOCK = 256;
constexpr int RU_FROWS_R    = 4;
constexpr int RU_MAX_CTXS   = 64;
constexpr int RU_MAX_SLOTS  = 512;

} // namespace

static __device__ unsigned int               g_ru_done[RU_MAX_SLOTS];
static __device__ int                        g_ru_last_slot_p1[RU_MAX_CTXS];
static __device__ ggml_cuda_router_union_map g_ru_union[RU_MAX_SLOTS];

namespace {

static bool ru_aligned(const void * ptr, size_t align) {
    return (reinterpret_cast<uintptr_t>(ptr) % align) == 0;
}

static bool ru_frows_bf16_f32_order() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_FROWS_BF16_F32_ORDER");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

static int ru_frows_nt() {
    static const int nt = [] {
        const char * e = std::getenv("GGML_CUDA_FROWS_NT");
        const int    v = (e != nullptr) ? std::atoi(e) : 0;
        return (v == 256) ? 256 : 128;
    }();
    return nt;
}

// Mirrors mmvf.cu launch_mul_mat_vec_f_cuda block-size selection for ncols.
static int64_t ru_mmvf_block_size(const int64_t ncols, const int warp_size, const int cc) {
    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2 * warp_size - 1) / (2 * warp_size);
    int64_t max_block_size  = 256;
    if (cc > GGML_CUDA_CC_OFFSET_AMD && cc < GGML_CUDA_CC_RDNA1) {
        max_block_size = 128;
    }
    for (int64_t block_size = 2 * warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2 * block_size - 1) / (2 * block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }
    return block_size_best;
}

struct ru_slot_key {
    const ggml_backend_cuda_context * ctx     = nullptr;
    const ggml_tensor *               ids     = nullptr;
    const void *                      ids_ptr = nullptr;

    bool operator==(const ru_slot_key & o) const {
        return ctx == o.ctx && ids == o.ids && ids_ptr == o.ids_ptr;
    }
};

struct ru_slot_key_hash {
    size_t operator()(const ru_slot_key & k) const noexcept {
        const size_t h1 = std::hash<const void *>{}(k.ctx);
        const size_t h2 = std::hash<const void *>{}(k.ids);
        const size_t h3 = std::hash<const void *>{}(k.ids_ptr);
        return h1 ^ (h2 * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL) ^ (h3 + (h1 << 6) + (h2 >> 2));
    }
};

struct ru_slot_entry {
    bool                               in_use   = false;
    ru_slot_key                        key      = {};
    int                                device   = -1;
    const ggml_cuda_router_union_map * dev_map  = nullptr;
    uint64_t                           tag      = 0;
    uint64_t                           lru_tick = 0;
};

struct ru_slot_table {
    std::mutex                                                   mtx;
    std::vector<bool>                                            ctx_in_use = std::vector<bool>(RU_MAX_CTXS, false);
    std::unordered_map<const ggml_backend_cuda_context *, int>   ctx_to_idx;
    std::vector<ru_slot_entry>                                   slots = std::vector<ru_slot_entry>(RU_MAX_SLOTS);
    std::unordered_map<ru_slot_key, int, ru_slot_key_hash>       key_to_slot;
    const ggml_cuda_router_union_map *                           dev_base[GGML_CUDA_MAX_DEVICES] = {};
    uint64_t                                                     next_tag = 1;
    uint64_t                                                     lru_seq  = 0;
};

static ru_slot_table & ru_slots() {
    static ru_slot_table tbl;
    return tbl;
}

static bool ru_acquire_slot(
        const ggml_backend_cuda_context & ctx,
        const ggml_tensor *               ids,
        int &                             out_ctx_idx,
        int &                             out_slot,
        uint64_t &                        out_tag) {
    if (ids == nullptr) {
        return false;
    }
    ru_slot_table & tbl = ru_slots();
    std::lock_guard<std::mutex> lock(tbl.mtx);

    int ctx_idx = -1;
    const auto ctx_it = tbl.ctx_to_idx.find(&ctx);
    if (ctx_it != tbl.ctx_to_idx.end()) {
        ctx_idx = ctx_it->second;
    } else {
        for (int c = 0; c < RU_MAX_CTXS; ++c) {
            if (!tbl.ctx_in_use[c]) {
                ctx_idx = c;
                tbl.ctx_in_use[c] = true;
                tbl.ctx_to_idx.emplace(&ctx, c);
                break;
            }
        }
    }
    if (ctx_idx < 0) {
        return false;
    }

    const int dev = ctx.device;
    const ggml_cuda_router_union_map * dev_base =
        (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) ? tbl.dev_base[dev] : nullptr;
    if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES && dev_base == nullptr) {
        ggml_cuda_set_device(dev);
        void * addr = nullptr;
        if (cudaGetSymbolAddress(&addr, g_ru_union) == cudaSuccess) {
            dev_base = static_cast<const ggml_cuda_router_union_map *>(addr);
            tbl.dev_base[dev] = dev_base;
        } else {
            (void) cudaGetLastError();
        }
    }

    const ru_slot_key key{ &ctx, ids, ids->data };
    int slot = -1;
    const auto slot_it = tbl.key_to_slot.find(key);
    if (slot_it != tbl.key_to_slot.end()) {
        slot = slot_it->second;
    } else {
        for (int s = 0; s < RU_MAX_SLOTS; ++s) {
            if (!tbl.slots[s].in_use) {
                slot = s;
                break;
            }
        }
        if (slot < 0) {
            uint64_t best_tick = UINT64_MAX;
            for (int s = 0; s < RU_MAX_SLOTS; ++s) {
                if (tbl.slots[s].lru_tick < best_tick) {
                    best_tick = tbl.slots[s].lru_tick;
                    slot = s;
                }
            }
            if (slot < 0) {
                return false;
            }
            tbl.key_to_slot.erase(tbl.slots[slot].key);
        }
        tbl.key_to_slot.emplace(key, slot);
    }

    const uint64_t tag = tbl.next_tag++;
    if (tbl.next_tag == 0) {
        tbl.next_tag = 1;
    }

    ru_slot_entry & entry = tbl.slots[slot];
    entry.in_use   = true;
    entry.key      = key;
    entry.device   = dev;
    entry.dev_map  = dev_base ? (dev_base + slot) : nullptr;
    entry.tag      = tag;
    entry.lru_tick = ++tbl.lru_seq;

    out_ctx_idx = ctx_idx;
    out_slot    = slot;
    out_tag     = tag;
    return true;
}

// Prevents compiler FMA reassociation across logit reduction boundary under -use_fast_math.
static __device__ __forceinline__ float ru_opaque(float v) {
#if defined(__CUDA_ARCH__)
    asm volatile("" : "+f"(v));
#endif
    return v;
}

// Weight unpacked I/O matching mmvf-rows.cu bit for bit.
template <typename WType> struct ru_frows_io;

template <> struct ru_frows_io<float> {
    using load_type = uint4;
    static constexpr int V = 4;
    static __device__ __forceinline__ void unpack(const uint4 & u, float (&f)[V]) {
        f[0] = __uint_as_float(u.x);
        f[1] = __uint_as_float(u.y);
        f[2] = __uint_as_float(u.z);
        f[3] = __uint_as_float(u.w);
    }
};

template <> struct ru_frows_io<uint16_t> {
    using load_type = uint2;
    static constexpr int V = 4;
    static __device__ __forceinline__ void unpack(const uint2 & u, float (&f)[V]) {
        f[0] = __uint_as_float(u.x << 16);
        f[1] = __uint_as_float(u.x & 0xFFFF0000u);
        f[2] = __uint_as_float(u.y << 16);
        f[3] = __uint_as_float(u.y & 0xFFFF0000u);
    }
};

template <> struct ru_frows_io<nv_bfloat16> {
    using load_type = uint4;
    static constexpr int V = 8;
    static __device__ __forceinline__ void unpack(const uint4 & u, float (&f)[V]) {
        const uint32_t w[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[2 * i + 0] = __uint_as_float(w[i] << 16);
            f[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
        }
    }
};

template <> struct ru_frows_io<half> {
    using load_type = uint4;
    static constexpr int V = 8;
    static __device__ __forceinline__ void unpack(const uint4 & u, float (&f)[V]) {
        const uint32_t w[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 h;
            memcpy(&h, &w[i], sizeof(h));
            const float2 t = __half22float2(h);
            f[2 * i + 0] = t.x;
            f[2 * i + 1] = t.y;
        }
    }
};

// Shared last-arriving CTA tail: replays topk_moe_row<256, HAS_BIAS> identically across T tokens
// and emits the compact unique-expert union map into union_out. Block dims must be (WARP_SIZE, WARPS, 1).
template <int NT_BLK, int T, bool HAS_BIAS>
static __device__ __forceinline__ void ru_finish_topk_and_union(
        const bool                   is_last,
        float *                      logits,
        float *                      weights,
        int32_t *                    ids,
        const float *                bias,
        const float                  clamp_val,
        const float                  scale_val,
        const topk_moe_config        config,
        ggml_cuda_router_union_map * union_out,
        const int                    ctx_idx,
        const int                    slot,
        const uint64_t               ids_tag) {
    if (!is_last) {
        return;
    }
    __threadfence();

    constexpr int NEXP   = GGML_CUDA_ROUTER_UNION_MAX_EXPERTS;
    constexpr int TOPK   = GGML_CUDA_ROUTER_UNION_MAX_TOPK;
    constexpr int WARPS  = NT_BLK / WARP_SIZE;
    constexpr int PASSES = (T + WARPS - 1) / WARPS;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int tid  = warp * WARP_SIZE + lane;

    __shared__ uint32_t           s_bitmap[8];
    __shared__ unsigned long long s_rmask[NEXP];

    if (union_out != nullptr) {
        if (tid < 8) {
            s_bitmap[tid] = 0u;
        }
        for (int idx = tid; idx < NEXP; idx += NT_BLK) {
            s_rmask[idx] = 0ull;
        }
    }

    // Read ALL T * 256 logits through L2 into registers BEFORE storing ids/weights so they may alias logits.
    float wt[PASSES][NEXP / WARP_SIZE];
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int r = warp + p * WARPS;
#pragma unroll
        for (int i = 0; i < NEXP / WARP_SIZE; ++i) {
            wt[p][i] = (r < T) ? __ldcg(logits + (int64_t) r * NEXP + i * WARP_SIZE + lane) : -INFINITY;
        }
    }

    __syncthreads();

#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int r = warp + p * WARPS;
        if (r < T) {
            topk_moe_row<NEXP, HAS_BIAS>(
                wt[p],
                weights + (int64_t) r * TOPK,
                ids + (int64_t) r * NEXP,
                bias,
                TOPK,
                clamp_val,
                scale_val,
                config);
        }
    }

    if (union_out == nullptr) {
        return;
    }

    __syncthreads();

    if (tid < T * TOPK) {
        const int tok = tid >> 3;
        const int k   = tid & 7;
        const int e   = ids[(int64_t) tok * NEXP + k];
        if ((unsigned) e < (unsigned) NEXP) {
            atomicOr(&s_bitmap[e >> 5], 1u << (e & 31));
            atomicOr(&s_rmask[e], 1ull << tid);
        }
    }

    __syncthreads();

    if (tid < WARP_SIZE) {
        const uint32_t word     = s_bitmap[tid >> 2];
        const uint32_t byte_val = (word >> ((tid & 3) * 8)) & 0xFFu;
        const int      cnt      = __popc(byte_val);

        int incl = cnt;
#pragma unroll
        for (int off = 1; off < WARP_SIZE; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, incl, off, WARP_SIZE);
            if (tid >= off) {
                incl += up;
            }
        }
        const int base_off = incl - cnt;
        const int total    = __shfl_sync(0xFFFFFFFFu, incl, WARP_SIZE - 1, WARP_SIZE);

        if (tid < 8) {
            union_out->bitmap[tid] = s_bitmap[tid];
        }
        if (tid == 0) {
            union_out->n_unique = total;
            union_out->n_tokens = T;
            union_out->ids_tag  = ids_tag;
        }

        int      pos = base_off;
        uint32_t m   = byte_val;
        while (m != 0u) {
            const int b = __ffs((int) m) - 1;
            m &= (m - 1u);
            const int e = tid * 8 + b;
            if (pos < GGML_CUDA_ROUTER_UNION_MAX_UNIQUE) {
                union_out->unique_experts[pos] = e;
                union_out->route_masks[pos]    = (uint64_t) s_rmask[e];
            }
            ++pos;
        }

        __syncwarp();
        if (tid == 0 && ctx_idx >= 0) {
            __threadfence();
            g_ru_last_slot_p1[ctx_idx] = slot + 1;
        }
    }
}

// Replays mul_mat_vec_f<WType, AccType, T, 256, false, false> (mmvf.cu) for 256 experts.
template <typename WType, typename AccType, int T, bool HAS_BIAS>
static __global__ void __launch_bounds__(RU_MMVF_BLOCK)
k_ru_mmvf(
        const WType *         w_ptr,
        const float *         y_ptr,
        float *               logits,
        float *               weights,
        int32_t *             ids,
        const float *         bias,
        const int             ncols2,
        const int64_t         stride_row,
        const int64_t         stride_col_y2,
        const float           clamp_val,
        const float           scale_val,
        const topk_moe_config config,
        const int             ctx_idx,
        const int             slot,
        const uint64_t        ids_tag) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int row  = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int tid  = warp * warp_size + lane;

    const WType * GGML_CUDA_RESTRICT w = w_ptr;
    const float * GGML_CUDA_RESTRICT y = y_ptr;
    ggml_cuda_pdl_sync();

    __shared__ float        buf_iw[warp_size];
    __shared__ unsigned int s_last;
    if (tid < warp_size) {
        buf_iw[tid] = 0.0f;
    }
    __syncthreads();

    float sumf[T];
#pragma unroll
    for (int j = 0; j < T; ++j) {
        sumf[j] = 0.0f;
    }

    const float2 * y2 = (const float2 *) y;
    const WType *  xr = w + (int64_t) row * stride_row;

    if constexpr (std::is_same_v<WType, float>) {
        const float2 * x2 = (const float2 *) xr;
        for (int col2 = tid; col2 < ncols2; col2 += RU_MMVF_BLOCK) {
            const float2 tmpx = x2[col2];
#pragma unroll
            for (int j = 0; j < T; ++j) {
                const float2 tmpy = y2[(int64_t) j * stride_col_y2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
            }
        }
    } else if constexpr (std::is_same_v<WType, nv_bfloat16>) {
        const nv_bfloat162 * x2 = (const nv_bfloat162 *) xr;
        for (int col2 = tid; col2 < ncols2; col2 += RU_MMVF_BLOCK) {
            const nv_bfloat162 tmpx = x2[col2];
#pragma unroll
            for (int j = 0; j < T; ++j) {
                const float2 tmpy = y2[(int64_t) j * stride_col_y2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
            }
        }
    } else if constexpr (std::is_same_v<WType, half>) {
        const half2 * x2 = (const half2 *) xr;
        if constexpr (std::is_same_v<AccType, float>) {
            for (int col2 = tid; col2 < ncols2; col2 += RU_MMVF_BLOCK) {
                const float2 tmpx = __half22float2(x2[col2]);
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    const float2 tmpy = y2[(int64_t) j * stride_col_y2 + col2];
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
                }
            }
        } else {
#ifdef FP16_AVAILABLE
            half2 sumh2[T];
#pragma unroll
            for (int j = 0; j < T; ++j) {
                sumh2[j] = make_half2(0.0f, 0.0f);
            }
            for (int col2 = tid; col2 < ncols2; col2 += RU_MMVF_BLOCK) {
                const half2 tmpx = x2[col2];
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    const float2 tmpy = y2[(int64_t) j * stride_col_y2 + col2];
                    sumh2[j] += tmpx * make_half2(tmpy.x, tmpy.y);
                }
            }
#pragma unroll
            for (int j = 0; j < T; ++j) {
                sumf[j] = __low2float(sumh2[j]) + __high2float(sumh2[j]);
            }
#else
            NO_DEVICE_CODE;
            return;
#endif
        }
    } else {
        static_assert(std::is_same_v<WType, void>, "unsupported weight type");
    }

#pragma unroll
    for (int j = 0; j < T; ++j) {
        sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);
        if (lane == 0) {
            buf_iw[warp] = sumf[j];
        }
        __syncthreads();
        if (tid < warp_size) {
            sumf[j] = buf_iw[tid];
            sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);
        }
        __syncthreads();
    }

    if (tid < T) {
        logits[(int64_t) tid * GGML_CUDA_ROUTER_UNION_MAX_EXPERTS + row] = ru_opaque(sumf[tid]);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const unsigned int prev = atomicAdd(&g_ru_done[slot], 1u);
        const bool         last = (prev == gridDim.x - 1);
        s_last = last ? 1u : 0u;
        if (last) {
            g_ru_done[slot] = 0u;
        }
        __threadfence();
    }
    __syncthreads();

    ru_finish_topk_and_union<RU_MMVF_BLOCK, T, HAS_BIAS>(
        s_last != 0u, logits, weights, ids, bias, clamp_val, scale_val, config,
        &g_ru_union[slot], ctx_idx, slot, ids_tag);
}

// Replays frows_kernel<WType, T, 4, NT> (mmvf-rows.cu) across 256 experts (grid = 64 blocks).
template <typename WType, int T, int NT, bool HAS_BIAS>
static __global__ void __launch_bounds__(NT)
k_ru_frows(
        const WType *         w_ptr,
        const float *         y_ptr,
        float *               logits,
        float *               weights,
        int32_t *             ids,
        const float *         bias,
        const int             nchunks,
        const int64_t         stride_row,
        const int64_t         stride_col_y,
        const float           clamp_val,
        const float           scale_val,
        const topk_moe_config config,
        const int             ctx_idx,
        const int             slot,
        const uint64_t        ids_tag) {
    using IO        = ru_frows_io<WType>;
    using load_type = typename IO::load_type;
    constexpr int R  = RU_FROWS_R;
    constexpr int V  = IO::V;
    constexpr int NW = NT / WARP_SIZE;

    ggml_cuda_pdl_sync();

    const int row0 = (int) blockIdx.x * R;
    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int tid  = warp * WARP_SIZE + lane;

    const load_type * xr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        xr[r] = (const load_type *) (w_ptr + (int64_t) (row0 + r) * stride_row);
    }
    const float4 * y4            = (const float4 *) y_ptr;
    const int64_t  stride_col_y4 = stride_col_y / 4;

    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < T; ++j) {
            acc[r][j] = 0.0f;
        }
    }

#pragma unroll 2
    for (int c = tid; c < nchunks; c += NT) {
        load_type w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            w[r] = __ldg(xr[r] + c);
        }
        float4 yv[T][V / 4];
#pragma unroll
        for (int j = 0; j < T; ++j) {
#pragma unroll
            for (int q = 0; q < V / 4; ++q) {
                yv[j][q] = __ldg(y4 + (int64_t) j * stride_col_y4 + (int64_t) c * (V / 4) + q);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float wf[V];
            IO::unpack(w[r], wf);
#pragma unroll
            for (int j = 0; j < T; ++j) {
#pragma unroll
                for (int q = 0; q < V / 4; ++q) {
                    acc[r][j] = fmaf(wf[4 * q + 0], yv[j][q].x, acc[r][j]);
                    acc[r][j] = fmaf(wf[4 * q + 1], yv[j][q].y, acc[r][j]);
                    acc[r][j] = fmaf(wf[4 * q + 2], yv[j][q].z, acc[r][j]);
                    acc[r][j] = fmaf(wf[4 * q + 3], yv[j][q].w, acc[r][j]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < T; ++j) {
#pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
                acc[r][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][j], off, WARP_SIZE);
            }
        }
    }

    __shared__ float        part[NW][R * T];
    __shared__ unsigned int s_last;
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < T; ++j) {
                part[warp][r * T + j] = acc[r][j];
            }
        }
    }
    __syncthreads();

    if (tid < R * T) {
        const int r = tid / T;
        const int j = tid % T;
        float sum = part[0][tid];
#pragma unroll
        for (int k = 1; k < NW; ++k) {
            sum += part[k][tid];
        }
        logits[(int64_t) j * GGML_CUDA_ROUTER_UNION_MAX_EXPERTS + row0 + r] = ru_opaque(sum);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const unsigned int prev = atomicAdd(&g_ru_done[slot], 1u);
        const bool         last = (prev == gridDim.x - 1);
        s_last = last ? 1u : 0u;
        if (last) {
            g_ru_done[slot] = 0u;
        }
        __threadfence();
    }
    __syncthreads();

    ru_finish_topk_and_union<NT, T, HAS_BIAS>(
        s_last != 0u, logits, weights, ids, bias, clamp_val, scale_val, config,
        &g_ru_union[slot], ctx_idx, slot, ids_tag);
}

template <typename WType, typename AccType, int T>
void ru_launch_mmvf_bias(
        const ggml_cuda_kernel_launch_params & lp,
        const WType * w, const float * y, float * logits, float * weights, int32_t * ids,
        const float * bias, int ncols2, int64_t stride_row, int64_t stride_col_y2,
        float clamp_val, float scale_val, topk_moe_config config,
        int ctx_idx, int slot, uint64_t ids_tag) {
    if (bias != nullptr) {
        ggml_cuda_kernel_launch(k_ru_mmvf<WType, AccType, T, true>, lp,
            w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2,
            clamp_val, scale_val, config, ctx_idx, slot, ids_tag);
    } else {
        ggml_cuda_kernel_launch(k_ru_mmvf<WType, AccType, T, false>, lp,
            w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2,
            clamp_val, scale_val, config, ctx_idx, slot, ids_tag);
    }
}

template <typename WType, typename AccType>
void ru_dispatch_mmvf(
        int T, cudaStream_t stream,
        const WType * w, const float * y, float * logits, float * weights, int32_t * ids,
        const float * bias, int ncols2, int64_t stride_row, int64_t stride_col_y2,
        float clamp_val, float scale_val, topk_moe_config config,
        int ctx_idx, int slot, uint64_t ids_tag) {
    const ggml_cuda_kernel_launch_params lp(
        dim3(GGML_CUDA_ROUTER_UNION_MAX_EXPERTS, 1, 1),
        dim3(WARP_SIZE, RU_MMVF_BLOCK / WARP_SIZE, 1),
        0,
        stream);
    switch (T) {
        case 1: ru_launch_mmvf_bias<WType, AccType, 1>(lp, w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2, clamp_val, scale_val, config, ctx_idx, slot, ids_tag); break;
        case 2: ru_launch_mmvf_bias<WType, AccType, 2>(lp, w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2, clamp_val, scale_val, config, ctx_idx, slot, ids_tag); break;
        case 3: ru_launch_mmvf_bias<WType, AccType, 3>(lp, w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2, clamp_val, scale_val, config, ctx_idx, slot, ids_tag); break;
        case 4: ru_launch_mmvf_bias<WType, AccType, 4>(lp, w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2, clamp_val, scale_val, config, ctx_idx, slot, ids_tag); break;
        case 5: ru_launch_mmvf_bias<WType, AccType, 5>(lp, w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2, clamp_val, scale_val, config, ctx_idx, slot, ids_tag); break;
        case 6: ru_launch_mmvf_bias<WType, AccType, 6>(lp, w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2, clamp_val, scale_val, config, ctx_idx, slot, ids_tag); break;
        case 7: ru_launch_mmvf_bias<WType, AccType, 7>(lp, w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2, clamp_val, scale_val, config, ctx_idx, slot, ids_tag); break;
        case 8: ru_launch_mmvf_bias<WType, AccType, 8>(lp, w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2, clamp_val, scale_val, config, ctx_idx, slot, ids_tag); break;
        default: GGML_ABORT("router-union mmvf: unsupported T=%d", T);
    }
}

template <typename WType, int T, int NT>
void ru_launch_frows_bias(
        const ggml_cuda_kernel_launch_params & lp,
        const WType * w, const float * y, float * logits, float * weights, int32_t * ids,
        const float * bias, int nchunks, int64_t stride_row, int64_t stride_col_y,
        float clamp_val, float scale_val, topk_moe_config config,
        int ctx_idx, int slot, uint64_t ids_tag) {
    if (bias != nullptr) {
        ggml_cuda_kernel_launch(k_ru_frows<WType, T, NT, true>, lp,
            w, y, logits, weights, ids, bias, nchunks, stride_row, stride_col_y,
            clamp_val, scale_val, config, ctx_idx, slot, ids_tag);
    } else {
        ggml_cuda_kernel_launch(k_ru_frows<WType, T, NT, false>, lp,
            w, y, logits, weights, ids, bias, nchunks, stride_row, stride_col_y,
            clamp_val, scale_val, config, ctx_idx, slot, ids_tag);
    }
}

template <typename WType, int NT>
void ru_dispatch_frows_t(
        int T, cudaStream_t stream,
        const WType * w, const float * y, float * logits, float * weights, int32_t * ids,
        const float * bias, int nchunks, int64_t stride_row, int64_t stride_col_y,
        float clamp_val, float scale_val, topk_moe_config config,
        int ctx_idx, int slot, uint64_t ids_tag) {
    const ggml_cuda_kernel_launch_params lp(
        dim3(GGML_CUDA_ROUTER_UNION_MAX_EXPERTS / RU_FROWS_R, 1, 1),
        dim3(WARP_SIZE, NT / WARP_SIZE, 1),
        0,
        stream);
    switch (T) {
        case 2: ru_launch_frows_bias<WType, 2, NT>(lp, w, y, logits, weights, ids, bias, nchunks, stride_row, stride_col_y, clamp_val, scale_val, config, ctx_idx, slot, ids_tag); break;
        case 3: ru_launch_frows_bias<WType, 3, NT>(lp, w, y, logits, weights, ids, bias, nchunks, stride_row, stride_col_y, clamp_val, scale_val, config, ctx_idx, slot, ids_tag); break;
        case 4: ru_launch_frows_bias<WType, 4, NT>(lp, w, y, logits, weights, ids, bias, nchunks, stride_row, stride_col_y, clamp_val, scale_val, config, ctx_idx, slot, ids_tag); break;
        case 5: ru_launch_frows_bias<WType, 5, NT>(lp, w, y, logits, weights, ids, bias, nchunks, stride_row, stride_col_y, clamp_val, scale_val, config, ctx_idx, slot, ids_tag); break;
        case 6: ru_launch_frows_bias<WType, 6, NT>(lp, w, y, logits, weights, ids, bias, nchunks, stride_row, stride_col_y, clamp_val, scale_val, config, ctx_idx, slot, ids_tag); break;
        case 7: ru_launch_frows_bias<WType, 7, NT>(lp, w, y, logits, weights, ids, bias, nchunks, stride_row, stride_col_y, clamp_val, scale_val, config, ctx_idx, slot, ids_tag); break;
        case 8: ru_launch_frows_bias<WType, 8, NT>(lp, w, y, logits, weights, ids, bias, nchunks, stride_row, stride_col_y, clamp_val, scale_val, config, ctx_idx, slot, ids_tag); break;
        default: GGML_ABORT("router-union frows: unsupported T=%d", T);
    }
}

template <typename WType>
void ru_dispatch_frows(
        int nt, int T, cudaStream_t stream,
        const WType * w, const float * y, float * logits, float * weights, int32_t * ids,
        const float * bias, int nchunks, int64_t stride_row, int64_t stride_col_y,
        float clamp_val, float scale_val, topk_moe_config config,
        int ctx_idx, int slot, uint64_t ids_tag) {
    if (nt == 256) {
        ru_dispatch_frows_t<WType, 256>(T, stream, w, y, logits, weights, ids, bias, nchunks, stride_row, stride_col_y, clamp_val, scale_val, config, ctx_idx, slot, ids_tag);
    } else {
        ru_dispatch_frows_t<WType, 128>(T, stream, w, y, logits, weights, ids, bias, nchunks, stride_row, stride_col_y, clamp_val, scale_val, config, ctx_idx, slot, ids_tag);
    }
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

} // namespace

bool ggml_cuda_q4_router_union_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_Q4_ROUTER_UNION");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

int64_t ggml_cuda_q4_router_union_count() {
    return g_ru_launch_count.load(std::memory_order_relaxed);
}

bool ggml_cuda_router_union_supported_shape(
        const ggml_tensor * w,
        const ggml_tensor * y,
        const ggml_tensor * mm,
        const ggml_tensor * weights,
        const ggml_tensor * ids,
        const ggml_tensor * bias,
        const int           cc,
        const int           warp_size,
        const bool          is_frows) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(w, y, mm, weights, ids, bias, cc, warp_size, is_frows);
    return false;
#else
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || warp_size != WARP_SIZE) {
        return false;
    }
    if (!w || !y || !mm || !weights || !ids) {
        return false;
    }
    if (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_F16) {
        return false;
    }
    if (y->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
            weights->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t K = w->ne[0];
    const int64_t T = y->ne[1];
    if (w->ne[1] != GGML_CUDA_ROUTER_UNION_MAX_EXPERTS || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    if (y->ne[0] != K || T < 1 || T > GGML_CUDA_ROUTER_UNION_MAX_TOKENS || y->ne[2] != 1 || y->ne[3] != 1) {
        return false;
    }
    if (mm->ne[0] != GGML_CUDA_ROUTER_UNION_MAX_EXPERTS || mm->ne[1] != T || mm->ne[2] != 1 || mm->ne[3] != 1) {
        return false;
    }
    if (weights->ne[0] != 1 || weights->ne[1] != GGML_CUDA_ROUTER_UNION_MAX_TOPK ||
            weights->ne[2] != T || weights->ne[3] != 1) {
        return false;
    }
    if (ids->ne[0] != GGML_CUDA_ROUTER_UNION_MAX_TOPK || ids->ne[1] != T || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(mm) || !ggml_is_contiguous(weights)) {
        return false;
    }
    if (ids->nb[0] != sizeof(int32_t) ||
            ids->nb[1] != (size_t) GGML_CUDA_ROUTER_UNION_MAX_EXPERTS * sizeof(int32_t) ||
            ids->nb[2] != ids->nb[1] * (size_t) T ||
            ids->nb[3] != ids->nb[2]) {
        return false;
    }

    if (bias != nullptr &&
            (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
             bias->ne[0] != GGML_CUDA_ROUTER_UNION_MAX_EXPERTS ||
             ggml_nelements(bias) != GGML_CUDA_ROUTER_UNION_MAX_EXPERTS)) {
        return false;
    }

    const size_t ts_w = ggml_type_size(w->type);
    if (is_frows) {
        const int V = (w->type == GGML_TYPE_F32) ? 4 : 8;
        if (T < 2 || K < V || (K % V) != 0 || (K / V) > INT_MAX) {
            return false;
        }
        if (w->nb[0] != ts_w || (w->nb[1] % 16) != 0) {
            return false;
        }
        if (y->nb[0] != sizeof(float) || (y->nb[1] % 16) != 0) {
            return false;
        }
    } else {
        if (K < 2 || (K % 2) != 0 || K > INT_MAX) {
            return false;
        }
        if (w->nb[0] != ts_w || (w->nb[1] % (2 * ts_w)) != 0) {
            return false;
        }
        if (y->nb[0] != sizeof(float) || (y->nb[1] % (2 * sizeof(float))) != 0) {
            return false;
        }
        if (ru_mmvf_block_size(K, warp_size, cc) != RU_MMVF_BLOCK) {
            return false;
        }
    }

    return true;
#endif
}

bool ggml_cuda_op_router_union(
        ggml_backend_cuda_context &     ctx,
        const ggml_tensor *             w,
        const ggml_tensor *             y,
        ggml_tensor *                   logits,
        ggml_tensor *                   weights,
        ggml_tensor *                   ids,
        const ggml_tensor *             clamp,
        const ggml_tensor *             scale,
        const ggml_tensor *             bias,
        const ggml_cuda_topk_moe_args & args,
        const bool                      is_frows) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, w, y, logits, weights, ids, clamp, scale, bias, args, is_frows);
    return false;
#else
    if (ctx.curr_stream_no != 0 || args.delayed_softmax || args.n_groups != 0) {
        return false;
    }
    const int dev       = ctx.device;
    const int cc        = ggml_cuda_info().devices[dev].cc;
    const int warp_size = ggml_cuda_info().devices[dev].warp_size;
    if (!ggml_cuda_router_union_supported_shape(w, y, logits, weights, ids, bias, cc, warp_size, is_frows)) {
        return false;
    }

    const size_t align_w = is_frows ? 16 : (2 * ggml_type_size(w->type));
    const size_t align_y = is_frows ? 16 : (2 * sizeof(float));
    if (!ru_aligned(w->data, align_w) || !ru_aligned(y->data, align_y)) {
        return false;
    }

    int      ctx_idx = -1;
    int      slot    = -1;
    uint64_t ids_tag = 0;
    if (!ru_acquire_slot(ctx, ids, ctx_idx, slot, ids_tag)) {
        return false;
    }

    const float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;
    const bool  with_norm = clamp != nullptr;
    const bool  norm_eps  = clamp != nullptr && clamp->op == GGML_OP_SCALE;
    const float clamp_val = clamp ? ggml_get_op_params_f32(clamp, norm_eps ? 1 : 0) : -INFINITY;

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = with_norm;
    config.norm_eps          = norm_eps;
    config.delayed_softmax   = false;
    config.n_groups          = 0;
    config.n_group_used      = 0;

    const int       T             = (int) y->ne[1];
    const int64_t   K             = w->ne[0];
    const int64_t   stride_row    = (int64_t) (w->nb[1] / ggml_type_size(w->type));
    const int64_t   stride_col_y  = (int64_t) (y->nb[1] / sizeof(float));
    const float *   y_d           = (const float *) y->data;
    float *         logits_d      = (float *) logits->data;
    float *         weights_d     = (float *) weights->data;
    int32_t *       ids_d         = (int32_t *) ids->data;
    const float *   bias_d        = bias ? (const float *) bias->data : nullptr;
    cudaStream_t    stream        = ctx.stream();
    const char *    mode_str      = nullptr;

    if (is_frows) {
        const int nt = ru_frows_nt();
        switch (w->type) {
            case GGML_TYPE_F32:
                ru_dispatch_frows<float>(nt, T, stream, (const float *) w->data, y_d, logits_d, weights_d, ids_d,
                    bias_d, (int) (K / 4), stride_row, stride_col_y, clamp_val, scale_val, config, ctx_idx, slot, ids_tag);
                mode_str = "frows_f32";
                break;
            case GGML_TYPE_F16:
                ru_dispatch_frows<half>(nt, T, stream, (const half *) w->data, y_d, logits_d, weights_d, ids_d,
                    bias_d, (int) (K / 8), stride_row, stride_col_y, clamp_val, scale_val, config, ctx_idx, slot, ids_tag);
                mode_str = "frows_f16";
                break;
            case GGML_TYPE_BF16:
                if (ru_frows_bf16_f32_order() && ggml_prec_get_acc(logits) == GGML_PREC_F32) {
                    ru_dispatch_frows<uint16_t>(nt, T, stream, (const uint16_t *) w->data, y_d, logits_d, weights_d, ids_d,
                        bias_d, (int) (K / 4), stride_row, stride_col_y, clamp_val, scale_val, config, ctx_idx, slot, ids_tag);
                    mode_str = "frows_bf16_f32order";
                } else {
                    ru_dispatch_frows<nv_bfloat16>(nt, T, stream, (const nv_bfloat16 *) w->data, y_d, logits_d, weights_d, ids_d,
                        bias_d, (int) (K / 8), stride_row, stride_col_y, clamp_val, scale_val, config, ctx_idx, slot, ids_tag);
                    mode_str = "frows_bf16_native";
                }
                break;
            default:
                return false;
        }
    } else {
        const int     ncols2        = (int) (K / 2);
        const int64_t stride_col_y2 = stride_col_y / 2;
        switch (w->type) {
            case GGML_TYPE_F32:
                ru_dispatch_mmvf<float, float>(T, stream, (const float *) w->data, y_d, logits_d, weights_d, ids_d,
                    bias_d, ncols2, stride_row, stride_col_y2, clamp_val, scale_val, config, ctx_idx, slot, ids_tag);
                mode_str = "mmvf_f32";
                break;
            case GGML_TYPE_BF16:
                ru_dispatch_mmvf<nv_bfloat16, float>(T, stream, (const nv_bfloat16 *) w->data, y_d, logits_d, weights_d, ids_d,
                    bias_d, ncols2, stride_row, stride_col_y2, clamp_val, scale_val, config, ctx_idx, slot, ids_tag);
                mode_str = "mmvf_bf16";
                break;
            case GGML_TYPE_F16: {
                const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec_get_acc(logits) : GGML_PREC_F32;
                if (prec == GGML_PREC_UNDEFINED) {
                    if (!fp16_available(cc)) {
                        return false;
                    }
                    ru_dispatch_mmvf<half, half>(T, stream, (const half *) w->data, y_d, logits_d, weights_d, ids_d,
                        bias_d, ncols2, stride_row, stride_col_y2, clamp_val, scale_val, config, ctx_idx, slot, ids_tag);
                    mode_str = "mmvf_f16_h2";
                } else {
                    ru_dispatch_mmvf<half, float>(T, stream, (const half *) w->data, y_d, logits_d, weights_d, ids_d,
                        bias_d, ncols2, stride_row, stride_col_y2, clamp_val, scale_val, config, ctx_idx, slot, ids_tag);
                    mode_str = "mmvf_f16_f32acc";
                }
                break;
            }
            default:
                return false;
        }
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[Q4-ROUTER-UNION] engaged first launch: K=%lld T=%d gate=%s mode=%s (256 experts top-8 + union map)\n",
            (long long) K, T,
            args.sigmoid ? "sigmoid" : (args.sqrt_softplus ? "sqrt_softplus" : "softmax"),
            mode_str);
    }
    g_ru_launch_count.fetch_add(1, std::memory_order_relaxed);
    return true;
#endif
}

const ggml_cuda_router_union_map * ggml_cuda_router_union_get_device_map(
        const ggml_backend_cuda_context & ctx,
        const ggml_tensor *               ids,
        uint64_t *                        out_tag) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, ids, out_tag);
    return nullptr;
#else
    if (ctx.curr_stream_no != 0 || ids == nullptr) {
        return nullptr;
    }
    ru_slot_table & tbl = ru_slots();
    std::lock_guard<std::mutex> lock(tbl.mtx);
    const ru_slot_key key{ &ctx, ids, ids->data };
    const auto it = tbl.key_to_slot.find(key);
    if (it == tbl.key_to_slot.end()) {
        return nullptr;
    }
    ru_slot_entry & entry = tbl.slots[it->second];
    if (!entry.in_use || entry.dev_map == nullptr) {
        return nullptr;
    }
    entry.lru_tick = ++tbl.lru_seq;
    if (out_tag != nullptr) {
        *out_tag = entry.tag;
    }
    return entry.dev_map;
#endif
}

bool ggml_cuda_router_union_get_last_map(
        ggml_backend_cuda_context &  ctx,
        ggml_cuda_router_union_map * out_map) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, out_map);
    return false;
#else
    if (out_map == nullptr || ctx.curr_stream_no != 0) {
        return false;
    }
    int ctx_idx = -1;
    int dev     = ctx.device;
    {
        ru_slot_table & tbl = ru_slots();
        std::lock_guard<std::mutex> lock(tbl.mtx);
        const auto it = tbl.ctx_to_idx.find(&ctx);
        if (it == tbl.ctx_to_idx.end()) {
            return false;
        }
        ctx_idx = it->second;
    }
    if (ctx_idx < 0 || ctx_idx >= RU_MAX_CTXS) {
        return false;
    }
    ggml_cuda_set_device(dev);
    cudaStream_t stream = ctx.stream();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int last_slot_p1 = 0;
    CUDA_CHECK(cudaMemcpyFromSymbol(
        &last_slot_p1, g_ru_last_slot_p1, sizeof(int),
        (size_t) ctx_idx * sizeof(int),
        cudaMemcpyDeviceToHost));
    const int slot = last_slot_p1 - 1;
    if (slot < 0 || slot >= RU_MAX_SLOTS) {
        return false;
    }
    CUDA_CHECK(cudaMemcpyFromSymbol(
        out_map, g_ru_union, sizeof(ggml_cuda_router_union_map),
        (size_t) slot * sizeof(ggml_cuda_router_union_map),
        cudaMemcpyDeviceToHost));
    return true;
#endif
}

void ggml_cuda_router_union_ctx_free(const ggml_backend_cuda_context * ctx) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(ctx);
#else
    if (ctx == nullptr) {
        return;
    }
    ru_slot_table & tbl = ru_slots();
    std::lock_guard<std::mutex> lock(tbl.mtx);
    for (int s = 0; s < RU_MAX_SLOTS; ++s) {
        if (tbl.slots[s].in_use && tbl.slots[s].key.ctx == ctx) {
            tbl.key_to_slot.erase(tbl.slots[s].key);
            tbl.slots[s] = ru_slot_entry{};
        }
    }
    const auto it = tbl.ctx_to_idx.find(ctx);
    if (it != tbl.ctx_to_idx.end()) {
        const int ctx_idx = it->second;
        if (ctx_idx >= 0 && ctx_idx < RU_MAX_CTXS) {
            tbl.ctx_in_use[ctx_idx] = false;
        }
        tbl.ctx_to_idx.erase(it);
    }
#endif
}
